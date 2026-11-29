import io
import json
import xml.etree.ElementTree as ET
import zipfile

import pytest

from message import malawi_validation as validation


def workbook(label="fraud", formula=False, duplicate_id=False):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        book = ET.Element("{" + ns + "}workbook")
        sheets = ET.SubElement(book, "{" + ns + "}sheets")
        for name in ["D_CHI", "D_HT", "D_MT", "telcoSMS_CHI", "telcoSMS_HT"]:
            ET.SubElement(sheets, "{" + ns + "}sheet", name=name)
        archive.writestr("xl/workbook.xml", ET.tostring(book))
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}"/>')
        for file, rows in [
            (
                "sheet2.xml",
                [
                    ("a", "Send money to this unknown caller", label),
                    ("a" if duplicate_id else "b", "Family lunch at noon", "normal"),
                ],
            ),
            ("sheet5.xml", [("t", "Your ordinary telecom balance notice", "normal")]),
        ]:
            sheet = ET.Element("{" + ns + "}worksheet")
            data = ET.SubElement(sheet, "{" + ns + "}sheetData")
            for i, values in enumerate([("ID", "Text", "Label"), *rows], 1):
                row = ET.SubElement(data, "{" + ns + "}row")
                for column, text in zip("ABC", values, strict=True):
                    cell = ET.SubElement(row, "{" + ns + "}c", r=f"{column}{i}", t="inlineStr")
                    inline = ET.SubElement(cell, "{" + ns + "}is")
                    ET.SubElement(inline, "{" + ns + "}t").text = text
                    if formula and column == "B" and i == 2:
                        ET.SubElement(cell, "{" + ns + "}f").text = "1+1"
            archive.writestr("xl/worksheets/" + file, ET.tostring(sheet))
    return buffer.getvalue()


@pytest.fixture
def small_counts(monkeypatch):
    monkeypatch.setattr(
        validation,
        "SHEETS",
        {
            "D_HT": ("sheet2.xml", "malawi_human", {"fraud": 1, "normal": 1}),
            "telcoSMS_HT": ("sheet5.xml", "malawi_telco", {"normal": 1}),
        },
    )


def test_malawi_selects_human_translations_and_retains_telecom_negatives(small_counts):
    rows, counts = validation.workbook_rows(workbook())
    assert [(r["source"], r["label"]) for r in rows] == [
        ("malawi_human", "1"),
        ("malawi_human", "0"),
        ("malawi_telco", "0"),
    ]
    assert counts["D_HT"] == {"fraud": 1, "normal": 1}


@pytest.mark.parametrize("changes", [{"label": "spam"}, {"duplicate_id": True}, {"formula": True}])
def test_malawi_rejects_ambiguous_labels_duplicate_ids_and_formulas(small_counts, changes):
    with pytest.raises(ValueError, match="labels changed|formula"):
        validation.workbook_rows(workbook(**changes))


def test_malawi_changed_frozen_model_is_rejected_before_any_scoring(tmp_path, monkeypatch):
    root = tmp_path / "cohort"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"frozen_model": {"threshold": 0.5}}))
    monkeypatch.setattr(validation, "model_identity", lambda _: {"threshold": 0.4})
    with pytest.raises(ValueError, match="Model changed"):
        validation.evaluate(
            root, tmp_path / "model", tmp_path / "out.json", tmp_path / "suite.json"
        )
    assert not (root / "predictions.json").exists()
    assert not (tmp_path / "out.json").exists()


def regression_snapshot(tmp_path, monkeypatch, protected=True):
    from message.data import write_json
    from message.model import sha256

    source, training, model = [tmp_path / name for name in ["original", "training", "model"]]
    for path in [source, training / "processed", training / "splits", model]:
        path.mkdir(parents=True)
    (source / "source.xlsx").write_bytes(b"original workbook")
    (source / "messages.csv").write_bytes(b"original messages")
    (source / "predictions.json").write_text("first immutable predictions")
    monkeypatch.setitem(validation.SOURCE, "sha256", sha256(source / "source.xlsx"))
    write_json(
        source / "manifest.json",
        {
            "messages_sha256": sha256(source / "messages.csv"),
            "references": {},
        },
    )
    (training / "processed/messages.csv").write_bytes(b"new protected training")
    write_json(
        training / "splits/manifest.json",
        {
            "group_overlap": 0,
            "evaluation_references": {str(source / "messages.csv"): sha256(source / "messages.csv")}
            if protected
            else {},
        },
    )
    (model / "pipeline.joblib").write_bytes(b"trusted fitted model")
    write_json(
        model / "manifest.json",
        {
            "model_version": "message-next",
            "model_sha256": sha256(model / "pipeline.joblib"),
            "threshold": 0.7,
            "dataset_sha256": sha256(training / "processed/messages.csv"),
            "split_manifest_sha256": sha256(training / "splits/manifest.json"),
        },
    )
    return source, training, model


def test_malawi_regression_requires_explicit_pre_fit_protection(tmp_path, monkeypatch):
    source, training, model = regression_snapshot(tmp_path, monkeypatch, protected=False)
    with pytest.raises(ValueError, match="explicitly protected"):
        validation.regression_copy(source, tmp_path / "next", model, training)
    assert not (tmp_path / "next").exists()


def test_malawi_regression_preserves_original_inputs_and_first_predictions(tmp_path, monkeypatch):
    from message.model import sha256

    source, training, model = regression_snapshot(tmp_path, monkeypatch)
    target = tmp_path / "next"
    result = validation.regression_copy(source, target, model, training)
    assert (target / "messages.csv").read_bytes() == (source / "messages.csv").read_bytes()
    assert (source / "predictions.json").read_text() == "first immutable predictions"
    assert not (target / "predictions.json").exists()
    assert result["frozen_model"]["model_version"] == "message-next"
    assert result["references"][str(training / "processed/messages.csv")] == sha256(
        training / "processed/messages.csv"
    )
    with pytest.raises(ValueError, match="first Malawi regression"):
        validation.regression_copy(source, target, model, training)


def test_malawi_regression_refuses_changed_source_workbook(tmp_path, monkeypatch):
    source, training, model = regression_snapshot(tmp_path, monkeypatch)
    (source / "source.xlsx").write_bytes(b"changed workbook")
    with pytest.raises(ValueError, match="source changed"):
        validation.regression_copy(source, tmp_path / "next", model, training)
    assert not (tmp_path / "next").exists()
