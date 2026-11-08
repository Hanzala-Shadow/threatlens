from message.semantic import SemanticFeatures, semantic_text, token_windows


def test_semantic_windows_keep_tail_requests_and_bound_encoder_work():
    tokens = list(range(1000))
    assert token_windows(tokens) == [tokens[:126], tokens[-126:]]
    assert token_windows([1, 2]) == [[1, 2]]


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
    assert state["encoder_dir"] is None and state["device"] == "cpu"
