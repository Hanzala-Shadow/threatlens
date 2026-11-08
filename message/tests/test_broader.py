import numpy as np

from message.broader import conversation_split, deduplicate, gateway_records, quarantine, record
from message.evaluate import metrics
from message.features import canonicalize, contact_canonicalize
from message.selection import select_threshold, threshold_counts


def test_redacted_and_original_entities_share_features():
    assert canonicalize("Visit <URL> or call <PHONE_NUMBER>") == canonicalize(
        "Visit https://bank.invalid/a or call 07700900123"
    )


def test_corpus_annotation_markers_are_removed():
    assert canonicalize("Dear <NAMED_ENTITY>, call on <DATE_TIME> at <LOCATION>") == (
        "dear , call on at"
    )


def test_bare_domains_share_url_features_without_losing_normal_sentence_words():
    assert canonicalize("Visit example.com/claim") == canonicalize("Visit <URL>")
    assert (
        canonicalize("Thanks.See you tomorrow e.g. at noon")
        == "thanks.see you tomorrow e.g. at noon"
    )


def test_shared_contact_features_preserve_the_call_to_action_across_destinations():
    assert (
        contact_canonicalize("Claim at https://example.com")
        == contact_canonicalize("Claim at 07700900123")
        == contact_canonicalize("Claim at person@example.com")
    )
    assert canonicalize("Claim at https://example.com") != canonicalize("Claim at 07700900123")


def test_gateway_parser_preserves_quoted_body_and_discards_sender_metadata():
    raw = (
        b"messageID,objectID,destination number,message,time,error in time\n"
        b'1,private-id,private-destination,"Verify account, then visit example.com",'
        b"private-sender,1700000000,0\n"
    )
    rows = gateway_records(raw, 10)
    assert len(rows) == 1
    assert rows[0]["text"] == "Verify account, then visit example.com"
    assert rows[0]["label"] == "1"
    assert "private" not in str(rows)


def test_weak_duplicates_never_replace_explicit_labels():
    rows, conflicts = deduplicate(
        [
            record("Lunch tomorrow?", 0, "smishdetect_english"),
            record("Lunch tomorrow?", 0, "nus_weak_negative"),
            record("Conflicting row", 0, "smishdetect_english"),
            record("Conflicting row", 1, "imc25_smishing"),
        ]
    )
    assert len(rows) == 1 and rows[0]["source"] == "smishdetect_english"
    assert conflicts == 1


def test_conversation_diagnostic_holds_out_whole_groups_deterministically():
    rows = [
        dict(record(f"Conversation {i}", 0, "nus_weak_negative"), group_id=str(i // 2))
        for i in range(100)
    ]
    fitting, diagnostic = conversation_split(rows)
    assert fitting and diagnostic
    assert {r["group_id"] for r in fitting}.isdisjoint(r["group_id"] for r in diagnostic)
    assert (fitting, diagnostic) == conversation_split(rows)
    assert len(fitting) + len(diagnostic) == len(rows)


def test_frozen_reference_removes_training_overlap_instead_of_test_rows():
    reference = [record("Verify your account at https://first.invalid", 1, "held_out")]
    candidates = [
        record("Verify your account at <URL>", 1, "imc25_smishing"),
        record("We will meet at the library tomorrow", 0, "smishdetect_english"),
    ]
    clean, removed = quarantine(reference, candidates)
    assert [r["label"] for r in clean] == ["0"]
    assert removed["frozen_evaluation_overlap"] == 1


def test_vectorized_threshold_counts_match_confusion_metrics_with_ties():
    labels, scores = [0, 1, 0, 1, 1], [0.1, 0.4, 0.4, 0.8, 0.9]
    thresholds = np.array([0.1, 0.4, 0.5, 0.9])
    precision, recall, fpr, f1, both = threshold_counts(labels, scores, thresholds)
    assert both
    for i, threshold in enumerate(thresholds):
        expected = metrics(labels, scores, threshold)
        assert [precision[i], recall[i], fpr[i], f1[i]] == [
            expected[k] for k in ["precision", "recall", "false_positive_rate", "f1"]
        ]


def test_channel_gate_cannot_hide_failed_sms_in_email_average():
    rows = [
        record(f"Example {i}", label, source)
        for i, (source, label) in enumerate(
            [
                ("enron_legitimate", 0),
                ("nazario_phishing", 1),
                ("smishdetect_english", 0),
                ("imc25_smishing", 1),
            ]
        )
    ]
    _, report = select_threshold(
        rows,
        [0.1, 0.9, 0.7, 0.6],
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
    )
    assert not report["targets_met"]


def test_broader_selection_requires_both_channels():
    rows = [
        record("Normal email", 0, "enron_legitimate"),
        record("Phishing email", 1, "nazario_phishing"),
    ]
    _, report = select_threshold(
        rows,
        [0.1, 0.9],
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
    )
    assert not report["targets_met"]


def test_weak_conversations_cannot_dilute_explicit_sms_false_positives():
    rows = [
        record("Normal email", 0, "enron_legitimate"),
        record("Phishing email", 1, "nazario_phishing"),
        record("Normal SMS", 0, "smishdetect_english"),
        record("Phishing SMS", 1, "imc25_smishing"),
    ]
    _, report = select_threshold(
        rows,
        [0.1, 0.95, 0.9, 0.8],
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
        conversation_scores=[0.1] * 1000,
    )
    assert not report["targets_met"]


def test_selection_uses_the_agreed_metrics_without_an_assumed_prevalence():
    rows = []
    scores = []
    for source, label, values in [
        ("enron_legitimate", 0, [0.1] * 20),
        ("nazario_phishing", 1, [0.95] * 20),
        ("smishdetect_english", 0, [0.1] * 19 + [0.8]),
        ("imc25_smishing", 1, [0.9] * 80 + [0.6] * 20),
    ]:
        rows.extend(record(f"{source} {i}", label, source) for i in range(len(values)))
        scores.extend(values)
    threshold, report = select_threshold(
        rows,
        scores,
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
    )
    assert report["targets_met"]
    assert threshold == 0.6
    assert report["channels"]["sms"]["false_positive_rate"] == 0.05


def test_each_weak_source_must_pass_without_dilution_by_another_source():
    rows = [
        record("Normal email", 0, "enron_legitimate"),
        record("Phishing email", 1, "nazario_phishing"),
        record("Normal SMS", 0, "smishdetect_english"),
        record("Phishing SMS", 1, "imc25_smishing"),
    ]
    _, report = select_threshold(
        rows,
        [0.1, 0.8, 0.1, 0.8],
        {"precision_minimum": 0.9, "recall_minimum": 0.85, "false_positive_rate_maximum": 0.05},
        conversation_scores=[0.1] * 1000 + [0.9] * 10,
        conversation_sources=["nus_weak_negative"] * 1000 + ["finee_weak_negative"] * 10,
    )
    assert not report["targets_met"]
    assert report["conversation_diagnostic"]["false_positive_rate"] < 0.05
    assert report["weak_source_diagnostics"]["finee_weak_negative"]["false_positive_rate"] == 1
