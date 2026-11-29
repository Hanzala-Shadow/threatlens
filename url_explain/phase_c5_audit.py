"""Read-only Phase C.5 score-transfer audit."""
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from .phase_c3_comparison import verified_rows, score
from .phase_c4_urlbert import URLClassifier, tokenize, run_batches
from .phase_a_dataset_audit import metadata, read_json
from .hybrid_serving import load_hybrid


def main():
    reports, artifacts = Path("url_explain/reports"), Path("artifacts")
    c1, c2, c3, c4, fit = [read_json(reports / name) for name in (
        "phase-c1-verification-v1.json", "phase-c2-catboost-v1.json", "phase-c3-comparison-v1.json",
        "phase-c4-comparison-v1.json", "phase-c4-training-v1.json")]
    manifest = read_json(artifacts / "manifest.json")
    if metadata(artifacts / "manifest.json") != c3["hybrid_manifest"]:
        raise ValueError("Hybrid manifest changed")
    if not c1["row_manifest"] == c2["row_manifest"] == c3["row_manifest"] == fit["row_manifest"]:
        raise ValueError("Row manifests differ")
    if metadata(Path(fit["model"]["path"])) != fit["model"] or metadata(Path(c2["artifact"]["path"])) != c2["artifact"]:
        raise ValueError("Candidate artifact changed")
    checkpoint = artifacts / manifest["encoder_directory"]
    if fit["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint records differ")
    for name, digest in fit["checkpoint_sha256"].items():
        if metadata(checkpoint / name)["sha256"] != digest:
            raise ValueError("Checkpoint changed")
    rows = verified_rows(c1)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model = URLClassifier(checkpoint)
    model.load_state_dict(load_file(fit["model"]["path"]), strict=True)
    hybrid = load_hybrid(artifacts, manifest)
    hybrid.encoder.batch_size = 64
    catboost = CatBoostClassifier(thread_count=4).load_model(c2["artifact"]["path"])
    if list(catboost.classes_) != [0, 1] or list(hybrid.head.classes_) != [0, 1]:
        raise ValueError("Positive class index mismatch")
    results = {}
    for cohort in ("calibration", "urlphish_v2", "hannousse_v3"):
        print(f"Auditing {cohort}", flush=True)
        part = rows[cohort]
        urls, labels, _ = zip(*part)
        y = np.array(labels)
        parsed = [urlsplit(url) for url in urls]
        root = np.array([p.path in ("", "/") for p in parsed])
        https = np.array([p.scheme == "https" for p in parsed])
        query = np.array([bool(p.query) for p in parsed])
        lengths = np.array(list(map(len, urls)))
        scores = score(hybrid, catboost, urls)
        # Use the original benign-only batch construction for exact calibration replay.
        if cohort == "calibration":
            scores["urlbert"] = np.empty(len(y))
            for label in (0, 1):
                indices = np.flatnonzero(y == label)
                _, values = run_batches(model, tokenizer, tokenize(tokenizer, [(urls[i], label) for i in indices]))
                scores["urlbert"][indices] = values
        else:
            _, scores["urlbert"] = run_batches(model, tokenizer, tokenize(tokenizer, list(zip(urls, labels))))
        groups = {"all": np.ones(len(y), dtype=bool), "root": root, "deep": ~root,
                  "query": query, "no_query": ~query, "https": https, "http": ~https}
        for name, length in {"short": lengths < 40, "medium": (lengths >= 40) & (lengths < 80), "long": lengths >= 80}.items():
            groups[f"{name}_root"] = length & root
            groups[f"{name}_deep"] = length & ~root
        result = {}
        for name, values in scores.items():
            source = c4 if name == "urlbert" else c3
            cutoff = source["cutoffs"]["0.1%"][name]["cutoff"]
            for budget, thresholds in source["cutoffs"].items():
                flags = values >= thresholds[name]["cutoff"]
                warnings = int((flags & (y == 0)).sum())
                if cohort == "calibration":
                    expected = thresholds[name]["warnings"]
                else:
                    expected = source["results"][cohort]["all"]["budgets"][budget]["metrics"][name]["warnings"]
                    if int((flags & (y == 1)).sum()) != source["results"][cohort]["all"]["budgets"][budget]["metrics"][name]["catches"]:
                        raise ValueError(f"Positive replay mismatch {cohort}/{name}/{budget}")
                if warnings != expected:
                    raise ValueError(f"Benign replay mismatch {cohort}/{name}/{budget}: {warnings} != {expected}")
            stats = {}
            for stratum, mask in groups.items():
                by_label = {}
                for label in (0, 1):
                    selected = values[mask & (y == label)]
                    if len(selected):
                        by_label[str(label)] = {"rows": len(selected), "warned": int((selected >= cutoff).sum()),
                                                "quantiles_p10_p50_p90_p99": np.quantile(selected, (.1,.5,.9,.99)).tolist()}
                if len(by_label) == 2:
                    stats[stratum] = {"labels": by_label, "auc": float(roc_auc_score(y[mask], values[mask]))}
                else:
                    stats[stratum] = {"labels": by_label}
            result[name] = stats
        results[cohort] = result
    output = {"sources": results, "verified_prior_warning_and_catch_counts": True,
              "row_manifest": c1["row_manifest"], "fit_checkpoint": fit["model"],
              "score_rule": "Class 1 predict_proba for CatBoost/hybrid; sigmoid of phishing-target BCE logit for fine-tuned URLBERT.",
              "deployed_hybrid_cutoff": manifest["threshold"]}
    with (reports / "phase-c5-transfer-audit-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        main()
