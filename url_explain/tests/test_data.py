from url_explain.data import clean_rows, domain_group, split_indices
from url_explain.urls import normalize_url


def test_normalization_and_domain_groups():
    assert normalize_url(" HTTPS://BÜCHER.example./A%2f?B=#frag ") == (
        "https://xn--bcher-kva.example/A%2f?B="
    )
    assert domain_group("https://a.b.example.co.uk/") == "example.co.uk"
    assert domain_group("https://tenant.github.io") == "tenant.github.io"
    assert domain_group("https://[2001:db8::1]:443/") == "2001:db8::1"


def test_clean_and_split():
    raw = [
        {"URL": f"https://example{index}.com/{label}", "label": str(label)}
        for index in range(28) for label in (0, 1)
    ]
    raw.extend([raw[0], {**raw[0], "label": "1"}, {"URL": "bad", "label": "0"}])
    rows, excluded = clean_rows(raw)
    assert excluded == {"duplicate": 2, "conflicting_urls": 1, "invalid": 1}
    assert next(row for row in rows if row[0] == "https://example1.com/0")[1] == 1
    splits = split_indices(rows)
    assert splits == split_indices(rows)
    assert sorted(index for indices in splits.values() for index in indices) == list(range(len(rows)))
    groups = [{rows[index][3] for index in indices} for indices in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
