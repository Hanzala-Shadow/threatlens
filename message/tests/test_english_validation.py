import io
import xml.etree.ElementTree as ET
import zipfile

import pytest

from message.english_validation import workbook_rows


def workbook(records, formula=False, fragmented=False):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    sheet = ET.Element("{" + ns + "}worksheet")
    data = ET.SubElement(sheet, "{" + ns + "}sheetData")
    for i, values in enumerate([("Corpus", "Labels"), *records], 1):
        row = ET.SubElement(data, "{" + ns + "}row")
        cells = values if i == 1 or fragmented else ("\t".join(values),)
        for col, value in zip("AB", cells, strict=False):
            cell = ET.SubElement(row, "{" + ns + "}c", r=col + str(i), t="inlineStr")
            inline = ET.SubElement(cell, "{" + ns + "}is")
            ET.SubElement(inline, "{" + ns + "}t").text = value
            if formula and i > 1:
                ET.SubElement(cell, "{" + ns + "}f").text = "1+1"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
    return buffer.getvalue()


def test_english_labels_preserve_only_declared_phishing_and_benign_classes():
    rows, counts, fragmented = workbook_rows(
        workbook(
            [
                ("Review your notes", "NOT-Malicious General Class"),
                ("Supply your password at the fake website", "Phishing"),
                ("Download executable", "Malware"),
            ]
        )
    )
    assert [r["label"] for r in rows] == ["0", "1"]
    assert counts == {"not-malicious general class": 1, "phishing": 1, "malware": 1}
    assert fragmented == 0


def test_english_unknown_labels_and_formulas_fail_closed():
    with pytest.raises(ValueError, match="category"):
        workbook_rows(workbook([("Example", "spam")]))
    with pytest.raises(ValueError, match="formula"):
        workbook_rows(workbook([("Example", "Phishing")], formula=True))


def test_english_split_message_is_quarantined_before_scoring():
    rows, counts, fragmented = workbook_rows(
        workbook([("First fragment", "continued body\tPhishing")], fragmented=True)
    )
    assert rows == [] and counts == {"phishing": 1} and fragmented == 1


def english_snapshot(tmp_path, protect=True):
    from message.data import write_json
    from message.model import sha256

    original, training, model = (tmp_path / name for name in ["original", "training", "model"])
    for path in [original, training / "processed", training / "splits", model]:
        path.mkdir(parents=True)
    (original / "messages.csv").write_text("frozen English messages")
    (original / "source.xlsx").write_bytes(b"original publisher workbook")
    (original / "predictions.json").write_text("preserved first predictions")
    write_json(
        original / "manifest.json",
        {
            "messages_sha256": sha256(original / "messages.csv"),
            "source_sha256": sha256(original / "source.xlsx"),
            "references": {},
        },
    )
    (training / "processed/messages.csv").write_text("new protected training snapshot")
    write_json(
        training / "splits/manifest.json",
        {
            "group_overlap": 0,
            "evaluation_references": {
                str(original / "messages.csv"): sha256(original / "messages.csv")
            }
            if protect
            else {},
        },
    )
    (model / "pipeline.joblib").write_bytes(b"trusted fitted pipeline")
    write_json(
        model / "manifest.json",
        {
            "model_sha256": sha256(model / "pipeline.joblib"),
            "dataset_sha256": sha256(training / "processed/messages.csv"),
            "split_manifest_sha256": sha256(training / "splits/manifest.json"),
        },
    )
    return original, training, model


def test_english_regression_requires_explicit_protection_by_the_new_training(tmp_path):
    from message.english_validation import regression_copy

    original, training, model = english_snapshot(tmp_path, protect=False)
    with pytest.raises(ValueError, match="explicitly protected"):
        regression_copy(original, tmp_path / "next", model, training)
    assert not (tmp_path / "next").exists()


def test_english_regression_keeps_original_messages_and_predictions(tmp_path):
    from message.english_validation import regression_copy

    original, training, model = english_snapshot(tmp_path)
    destination = tmp_path / "next"
    manifest = regression_copy(original, destination, model, training)
    assert (destination / "messages.csv").read_bytes() == (original / "messages.csv").read_bytes()
    assert manifest["protected_reference_path"] == str(original / "messages.csv")
    assert "Observed" in manifest["role"]
    assert not (destination / "predictions.json").exists()
    assert (original / "predictions.json").read_text() == "preserved first predictions"
    with pytest.raises(ValueError, match="first predictions"):
        regression_copy(original, destination, model, training)


def test_english_regression_rejects_changed_original_messages(tmp_path):
    from message.english_validation import regression_copy

    original, training, model = english_snapshot(tmp_path)
    (original / "messages.csv").write_text("changed cohort")
    with pytest.raises(ValueError, match="changed"):
        regression_copy(original, tmp_path / "next", model, training)
    assert not (tmp_path / "next").exists()
