from message.semantic import SemanticFeatures, semantic_text, window_plan


def test_semantic_windows_keep_tail_requests_and_bound_encoder_work():
    assert window_plan([1000, 2]) == [("right", [0, 1]), ("left", [0])]
    assert window_plan([2]) == [("right", [0])]


def test_semantic_masking_preserves_negation_and_requests():
    assert "never share" in semantic_text("Never share OTP 123456.")
    result = semantic_text("Send your PIN at https://bad.invalid/verify now.")
    assert "send your pin" in result and "website" in result
    assert "bad.invalid" not in result


def test_serialized_features_do_not_store_devices_or_runtime_objects():
    features = SemanticFeatures("/temporary/encoder", device="cuda")
    features._encoder, features._tokenizer = object(), object()
    state = features.__getstate__()
    assert state["_encoder"] is None and state["_tokenizer"] is None
    assert state["_tail_tokenizer"] is None
    assert state["encoder_dir"] is None and state["device"] == "cpu"
