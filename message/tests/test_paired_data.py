from collections import Counter

from message.data import split_rows
from message.paired_data import balance_controls, generate, link_families


def test_complete_receipt_families_cannot_cross_partitions():
    rows, families, pairs = generate()
    assert (rows, families, pairs) == generate()
    grouped = link_families(balance_controls(rows, families, pairs), families)
    parts = split_rows(grouped)
    roles = {}
    for name, part in parts.items():
        for row in part:
            roles.setdefault(families[row["message_id"]], set()).add(name)
    assert all(len(values) == 1 for values in roles.values())
    for family in roles:
        counts = Counter(r["label"] for r in grouped if families[r["message_id"]] == family)
        assert counts == {"0": 10, "1": 10}
    by_pair = {}
    for row in grouped:
        by_pair.setdefault(pairs[row["message_id"]], {})[row["label"]] = row["text"]
    assert all(pair["1"].startswith(pair["0"] + " ") for pair in by_pair.values())


def test_family_links_preserve_transitive_existing_template_groups():
    rows = [
        {"message_id": "a", "group_id": "one"},
        {"message_id": "b", "group_id": "two"},
        {"message_id": "c", "group_id": "two"},
        {"message_id": "d", "group_id": "three"},
    ]
    grouped = link_families(rows, {"a": "first", "b": "first", "c": "second", "d": "second"})
    assert len({r["group_id"] for r in grouped}) == 1
