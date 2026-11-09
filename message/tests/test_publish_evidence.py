import pytest

from message.publish import evidence_versions


def test_diagnostic_counts_and_actual_service_model_versions_are_distinct():
    assert evidence_versions({"cases": 3, "provider_manifest_sha256": "fixture"}) == set()
    assert evidence_versions({}) == set()
    assert evidence_versions(
        {
            "cases": {
                "scored": {
                    "response": {"result": {"message_score": {"model_version": "frozen"}}}
                },
                "partial": {"response": {"result": {"message_score": None}}},
                "error": {"response": {"result": None}},
            }
        }
    ) == {"frozen"}


@pytest.mark.parametrize("cases", [-1, True, [], "3"])
def test_malformed_case_collections_cannot_bypass_evidence_validation(cases):
    with pytest.raises(ValueError, match="cases must be"):
        evidence_versions({"cases": cases})
