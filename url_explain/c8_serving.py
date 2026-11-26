"""Serve the registered C8 URLBERT mixture from a trusted local MLflow artifact."""

import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np


VERSION = "c8-urlbert-mixture-v1"
PROBE_URL = "https://example.invalid/"


@dataclass(frozen=True)
class C8Model:
    predictor: object
    frame_factory: object
    threshold: float
    version: str = VERSION

    def score(self, normalized):
        frame = self.frame_factory({"normalized_url": [normalized]})
        rows = self.predictor.predict(frame).to_dict(orient="records")
        if len(rows) != 1 or set(rows[0]) != {"phishing_probability", "warning"}:
            raise ValueError("Unexpected C8 prediction columns or row count")
        raw_score = rows[0]["phishing_probability"]
        warning = rows[0]["warning"]
        if (
            not isinstance(raw_score, Real)
            or isinstance(raw_score, (bool, np.bool_))
            or not isinstance(warning, (bool, np.bool_))
        ):
            raise ValueError("Invalid C8 score or warning type")
        score = float(raw_score)
        if (
            not math.isfinite(score)
            or not 0 <= score <= 1
            or bool(warning) != (score >= self.threshold)
        ):
            raise ValueError("Invalid C8 score or warning")
        return score


def load_c8(directory, *, pyfunc_loader=None, frame_factory=None):
    directory = Path(directory)
    if not (directory / "MLmodel").is_file() or not (
        directory / "code" / "c8_mlflow_loader.py"
    ).is_file():
        raise ValueError("Expected the registered C8 MLflow model directory")
    if pyfunc_loader is None:
        from mlflow.pyfunc import load_model

        pyfunc_loader = load_model
    if frame_factory is None:
        from pandas import DataFrame

        frame_factory = DataFrame
    predictor = pyfunc_loader(str(directory))
    saved = predictor.unwrap_python_model()
    expected = json.loads(
        (Path(__file__).parent / "reports" / "phase-c8-comparison-v1.json").read_text()
    )["cutoffs"]["0.1%"]["mixture"]["cutoff"]
    threshold = getattr(saved, "threshold", None)
    if (
        type(saved).__name__ != "C8Model"
        or not isinstance(threshold, Real)
        or isinstance(threshold, (bool, np.bool_))
        or not math.isfinite(float(threshold))
        or not math.isclose(float(threshold), expected, rel_tol=0, abs_tol=1e-9)
        or getattr(saved, "max_tokens", None) != 512
    ):
        raise ValueError("C8 artifact does not match the frozen mixture operating point")
    model = C8Model(predictor, frame_factory, float(threshold))
    model.score(PROBE_URL)
    return model
