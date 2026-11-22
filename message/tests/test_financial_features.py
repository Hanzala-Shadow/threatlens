from message.augmentation import generate
from message.financial_features import financial_canonicalize, financial_contact


def test_compact_receipt_fields_preserve_transaction_context():
    result = financial_canonicalize(
        "Acct: ****1234Amt: NGN5000DRDesc: ATM withdrawalAvail Bal: NGN9000"
    )
    assert "account" in result and "amount" in result
    assert "debit description" in result and "available balance" in result
    assert "1234" not in result and "5000" not in result and "9000" not in result


def test_destinations_and_receipt_format_do_not_erase_fraudulent_requests():
    result = financial_contact(
        "Acct: 1234Amt: NGN50. Send your PIN and OTP to secure22.com/verify now."
    )
    assert "send your pin and otp" in result
    assert "contacttoken" in result
    assert "secure22" not in result
    warning = financial_canonicalize("Dr Ali says never share your PIN or OTP.")
    assert "never share your pin or otp" in warning
    assert "debit" not in warning


def test_controlled_examples_are_deterministic_and_training_only():
    rows, conflicts = generate()
    assert (rows, conflicts) == generate()
    assert conflicts == 0
    assert {row["label"] for row in rows} == {"0", "1"}
    assert {row["source"] for row in rows} == {"notification_synthetic"}
    assert all(row["group_id"].startswith("receipt-") for row in rows)
