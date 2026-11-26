import copy
import csv
import io
import json
from pathlib import Path

import pytest

from message import train_projection_audit as audit


def examples():
    return [
        {
            "message_id": "private-row-a",
            "text": "Payment 100",
            "label": "0",
            "source": "a",
            "group_id": "one",
        },
        {
            "message_id": "private-row-b",
            "text": "Payment 200",
            "label": "1",
            "source": "b",
            "group_id": "two",
        },
        {
            "message_id": "private-row-c",
            "text": "Routine update",
            "label": "0",
            "source": "a",
            "group_id": "three",
        },
        {
            "message_id": "private-row-d",
            "text": "Routine update",
            "label": "0",
            "source": "a",
            "group_id": "three",
        },
        {
            "message_id": "private-row-e",
            "text": "Different phrase",
            "label": "1",
            "source": "b",
            "group_id": "four",
        },
    ]


def small_policy(rows):
    policy = copy.deepcopy(audit.load_policy())
    policy["training_rows"] = len(rows)
    policy["training_source_counts"] = {"a": 3, "b": 2}
    unique = list(dict.fromkeys(audit.contact_independent_text(r["text"]) for r in rows))
    policy["projected_unique_inputs"] = len(unique)
    policy["projection_order_sha256"] = audit.digest(
        json.dumps(unique, ensure_ascii=False).encode()
    )
    return policy


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    rows = examples()
    policy = small_policy(rows)
    folder = tmp_path / "data/intent-0.14.0/splits"
    folder.mkdir(parents=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (folder / "train.csv").write_text(text.getvalue())
    train_sha = audit.digest((folder / "train.csv").read_bytes())
    (folder / "manifest.json").write_text(json.dumps({"splits": {"train": {"sha256": train_sha}}}))
    records = {}
    for name, entry in policy["retrieval_allowlist"].items():
        body = (tmp_path / "data/intent-0.14.0" / name).read_bytes()
        entry["sha256"] = audit.digest(body)
        records[name] = {
            "sha256": audit.digest(body),
            "md5": audit.digest(body, "md5"),
            "size": len(body),
        }
    evidence = {
        "stage": policy["stage"],
        "source_commit": "fixture",
        "policy_sha256": audit.POLICY_SHA256,
        "directory_md5": policy["training_pointer"]["directory_md5"],
        "directory_object_gets": 1,
        "data_object_gets": 2,
        "whole_directory_pulled": False,
        "original_files": records,
    }
    retrieval = tmp_path / "retrieval.json"
    retrieval.write_text(json.dumps(evidence))
    monkeypatch.setattr(audit, "load_policy", lambda *args: policy)
    monkeypatch.setattr(audit, "runtime", lambda *args: {"source_commit": "fixture"})
    return tmp_path, rows, policy, retrieval


def test_original_train_only_protocol_is_bound():
    policy = audit.load_policy()
    assert policy["execution_budget"]["classifier_fits"] == 0
    assert set(policy["retrieval_allowlist"]) == {"splits/train.csv", "splits/manifest.json"}


def test_projection_conflicts_are_distinct_from_raw_duplicates():
    rows = examples()
    report = audit.audit_rows(rows, small_policy(rows))
    raw, projected = report["raw_text_groups"], report["projected_text_groups"]
    assert raw["groups"] == 4 and raw["mixed_label_groups"] == 0
    assert projected["groups"] == 3 and projected["mixed_label_groups"] == 1
    assert projected["rows_in_mixed_label_groups"] == 2
    assert projected["mixed_label_row_counts"] == {"0": 1, "1": 1}
    assert projected["duplicate_excess_rows"] == 2
    assert projected["rows_in_duplicate_groups"] == 4
    assert report["projected_duplicate_groups_spanning"] == {
        "multiple_raw_texts": 1,
        "multiple_sources": 1,
        "multiple_original_groups": 1,
    }
    assert report["sources"]["a"]["projected_conflict_rows"] == 1
    assert report["sources"]["b"]["projected_conflict_rows"] == 1
    assert sum(v["rows"] for v in projected["size_buckets"].values()) == 5


def test_raw_conflicting_labels_are_counted_without_relabelling():
    rows = examples()
    rows[3]["label"] = "1"
    before = copy.deepcopy(rows)
    report = audit.audit_rows(rows, small_policy(rows))
    assert report["raw_text_groups"]["mixed_label_groups"] == 1
    assert report["projected_text_groups"]["mixed_label_groups"] == 2
    assert rows == before


@pytest.mark.parametrize("mutation", ["row", "source", "label", "projection", "schema"])
def test_changed_train_bindings_stop(mutation):
    rows = examples()
    policy = small_policy(rows)
    if mutation == "row":
        rows.pop()
    if mutation == "source":
        rows[0]["source"] = "unexpected"
    if mutation == "label":
        rows[0]["label"] = "unknown"
    if mutation == "projection":
        rows.reverse()
    if mutation == "schema":
        del rows[0]["group_id"]
    with pytest.raises(audit.AuditError):
        audit.audit_rows(rows, policy)


def test_only_train_csv_is_read_once_and_no_text_is_exported(workspace, monkeypatch):
    root, rows, _, retrieval = workspace
    forbidden = root / "data/intent-0.14.0/splits/test.csv"
    forbidden.write_text("forbidden heldout sentinel")
    original_open = Path.open
    reads = []

    def guarded_open(path, *args, **kwargs):
        if path.suffix == ".csv":
            assert path.name == "train.csv"
            reads.append(path.name)
        assert path.suffix not in {".npy", ".safetensors"}
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = audit.run(root, root / "first", retrieval)
    assert report["status"] == "passed" and reads == ["train.csv"]
    assert report["training_csv_reads"] == 1
    assert all(
        report[k] == 0 for k in ["classifier_fits", "accuracy_evaluations", "heldout_csv_reads"]
    )
    exported = json.dumps(report)
    assert all(r["text"] not in exported and r["message_id"] not in exported for r in rows)
    first = (root / "first/coherence.json").read_bytes()
    with pytest.raises(FileExistsError):
        audit.run(root, root / "first", retrieval)
    assert (root / "first/coherence.json").read_bytes() == first


def test_changed_csv_fails_and_preserves_first_input_bytes(workspace):
    root, _, _, retrieval = workspace
    path = root / "data/intent-0.14.0/splits/train.csv"
    path.write_bytes(b"changed original bytes")
    report = audit.run(root, root / "failed", retrieval)
    assert report["status"] == "failed" and report["training_csv_reads"] == 1
    assert path.read_bytes() == b"changed original bytes"
    assert report["classifier_fits"] == 0


@pytest.mark.parametrize("extra", ["population", "metadata", "whole_directory"])
def test_extra_retrieved_scope_is_rejected(workspace, extra):
    root, _, _, retrieval = workspace
    evidence = json.loads(retrieval.read_text())
    if extra == "population":
        evidence["original_files"]["splits/test.csv"] = {}
    if extra == "metadata":
        evidence["original_files"]["splits/train.csv"]["text"] = "private sentinel"
    if extra == "whole_directory":
        evidence["whole_directory_pulled"] = True
    retrieval.write_text(json.dumps(evidence))
    report = audit.run(root, root / "failed", retrieval)
    assert report["status"] == "failed" and "counts" not in report
    assert "private sentinel" not in json.dumps(report)


def test_symlinked_training_input_is_rejected(workspace):
    root, _, _, retrieval = workspace
    path = root / "data/intent-0.14.0/splits/train.csv"
    target = root / "copy.csv"
    target.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target)
    report = audit.run(root, root / "failed", retrieval)
    assert report["status"] == "failed" and report["training_csv_reads"] == 0


def test_object_selection_returns_only_train_and_manifest():
    policy = copy.deepcopy(audit.load_policy())
    entries = [
        {"relpath": name, "md5": "a" * 32}
        for name in [
            "splits/train.csv",
            "splits/manifest.json",
            "splits/test.csv",
            "processed/messages.csv",
        ]
    ]
    body = json.dumps(entries).encode()
    policy["training_pointer"].update(
        directory_md5=audit.digest(body, "md5") + ".dir", directory_files=4
    )
    assert set(audit.select_training_objects(body, policy)) == {
        "splits/train.csv",
        "splits/manifest.json",
    }
    with pytest.raises(audit.AuditError, match="directory object"):
        audit.select_training_objects(body + b" ", policy)


@pytest.mark.parametrize("name", ["../other", "/absolute", "splits/./test.csv", "splits/train.csv"])
def test_unsafe_or_duplicate_directory_entries_stop(name):
    policy = copy.deepcopy(audit.load_policy())
    entries = [
        {"relpath": n, "md5": "a" * 32} for n in ["splits/train.csv", "splits/manifest.json", name]
    ]
    body = json.dumps(entries).encode()
    policy["training_pointer"].update(
        directory_md5=audit.digest(body, "md5") + ".dir", directory_files=3
    )
    with pytest.raises(audit.AuditError):
        audit.select_training_objects(body, policy)
