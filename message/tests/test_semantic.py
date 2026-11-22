import numpy as np

from message.model import MessageModel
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


def test_length_bucketing_restores_scores_to_original_message_order():
    class Pipeline:
        def predict_proba(self, texts):
            self.seen = texts
            scores = np.asarray([len(text) / 10 for text in texts])
            return np.column_stack([1 - scores, scores])

    model = MessageModel.__new__(MessageModel)
    model.manifest = {"encoder": {"revision": "test"}}
    model.pipeline, model.positive_index = Pipeline(), 1
    assert model.scores(["dddd", "a", "ccc"], length_sorted=True) == [0.4, 0.1, 0.3]
    assert model.pipeline.seen == ["a", "ccc", "dddd"]
    assert model.scores([], length_sorted=True) == []
