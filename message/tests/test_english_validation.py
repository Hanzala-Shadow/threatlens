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
