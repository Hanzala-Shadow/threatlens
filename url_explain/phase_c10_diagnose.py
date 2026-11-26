"""Replay frozen C.9 inference and audit benign score distribution transfer."""
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from .hybrid_serving import load_hybrid
from .phase_a_dataset_audit import metadata, read_json
from .phase_c4_urlbert import SETTINGS, URLClassifier, run_batches, tokenize
from .phase_c8_experiment import SPLIT_HASH, gate, hybrid_scores, inputs, verified_plans
from .phase_c9_comparison import BUDGETS, REPORTS, embed, hybrid_predict

OUT = REPORTS / "phase-c10-diagnostics-v1.json"


def bucket(value, bounds):
    for bound in bounds:
        if value < bound:
            return f"lt_{bound}"
    return f"ge_{bounds[-1]}"


def strata(rows):
    labels = defaultdict(list)
    for i, (url, _, _, source, *_rest) in enumerate(rows):
        p = urlsplit(url)
        route = "root" if p.path in ("", "/") else "deep"
        q = "none" if not p.query else "one" if "&" not in p.query else "multiple"
        length = bucket(len(url), (40, 80, 160))
        for key, value in {
            "route": route, "scheme": p.scheme, "query_fields": q, "url_chars": length,
            "hostname_chars": bucket(len(p.hostname), (15, 25, 40)),
            "path_chars": bucket(len(p.path), (2, 16, 40, 80)),
            "source": source.split("/")[0], "route_scheme_query_length": "/".join((route, p.scheme, q, length)),
        }.items():
            labels[key, value].append(i)
    labels["all", "all"] = list(range(len(rows)))
    return {key: np.array(indices) for key, indices in labels.items()}


def summaries(rows, scores, cutoffs):
    groups = strata(rows)
    output = {}
    for name, values in scores.items():
        output[name] = {}
        for (dimension, value), indices in groups.items():
            v = values[indices]
            row = {"benign": len(v), "domains": len({rows[i][2] for i in indices})}
            row["warning_counts"] = {b: int((v >= cutoffs[b][name]["cutoff"]).sum()) for b in BUDGETS}
            row["warning_rates"] = {b: n/len(v) for b,n in row["warning_counts"].items()}
            if dimension == "all":
                row.update(score_quantiles=dict(zip(("p10","p50","p90","p99","p999","max"),
                                  np.quantile(v, (.1,.5,.9,.99,.999,1)).tolist())),
                           score_exactly_one=int((v == 1).sum()), score_near_one=int((v >= 1-1e-6).sum()),
                           distinct_scores=len(np.unique(v)))
                row["boundary"] = {b: {"equal_to_cutoff": int((v == cutoffs[b][name]["cutoff"]).sum()),
                                       "above_or_equal": row["warning_counts"][b]}
                                   for b in BUDGETS}
            output[name].setdefault(dimension, {})[value] = row
    return output


def main():
    if OUT.exists():
        raise FileExistsError("First diagnostic result already exists")
    path = REPORTS / "phase-c9-comparison-v1.json"
    c9 = read_json(path)
    c8_path = REPORTS / "phase-c8-comparison-v1.json"
    c8 = read_json(c8_path)
    if metadata(c8_path) != c9["c8_first_run"] or c9["split_sha256"] != SPLIT_HASH:
        raise ValueError("Frozen experiment inputs differ")
    if metadata(Path(c9["preregistration"]["path"])) != c9["preregistration"]:
        raise ValueError("C.9 specification changed")
    if any(version(package) != expected for package, expected in c9["runtime"].items()):
        raise ValueError("Runtime differs")
    gate()
    plans = verified_plans()
    artifacts = Path("artifacts")
    manifest = read_json(artifacts / "manifest.json")
    if manifest["threshold"] != c9["deployed_hybrid_cutoff"]:
        raise ValueError("Deployment reference cutoff differs")
    checkpoint = artifacts / manifest["encoder_directory"]
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    reference = load_hybrid(artifacts, manifest)
    reference.encoder.batch_size = 64
    base = URLClassifier(checkpoint).encoder.eval()
    bundles, models = {}, {}
    for arm in ("control", "mixture"):
        model_entry = c8["training"][arm]["artifact"]
        hybrid_entry = c9["training"][arm]["artifact"]
        for entry in (model_entry, hybrid_entry):
            if metadata(Path(entry["path"])) != entry:
                raise ValueError("Frozen candidate artifact differs")
        model = URLClassifier(checkpoint)
        model.load_state_dict(load_file(model_entry["path"]), strict=True)
        models["urlbert_"+arm] = model
        saved = joblib.load(hybrid_entry["path"])
        bundles["hybrid_"+arm] = tuple(saved[key] for key in ("scaler","lexical","head"))
    cutoffs = c9["cutoffs"]
    results = {}
    for role in ("calibration", "selection_urlphish_v2", "selection_hannousse_v3"):
        print(f"Replaying {role}", flush=True)
        part = plans[role]
        # Preserve the original full-cohort batch layout, then select benign rows.
        data = tokenize(tokenizer, inputs(part))
        torch.set_num_threads(SETTINGS["threads"] if role == "calibration" else 4)
        vectors = embed(base, tokenizer, data)
        urls = [row[0] for row in part]
        scores = {name: hybrid_predict(bundle, urls, vectors) for name, bundle in bundles.items()}
        scores.update({name: run_batches(model, tokenizer, data)[1] for name, model in models.items()})
        scores["frozen_hybrid"] = hybrid_scores(reference, part)
        y = np.array([row[1] for row in part])
        for name, values in scores.items():
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite frozen score")
            for budget in BUDGETS:
                flagged = values >= cutoffs[budget][name]["cutoff"]
                target = cutoffs[budget][name] if role == "calibration" else (
                    c9["results"][role.removeprefix("selection_")]["all"]["models"][name]["budgets"][budget])
                if int((flagged & (y == 0)).sum()) != target["warnings"]:
                    raise ValueError(f"Warning replay differs for {role}/{name}/{budget}")
                if "catches" in target and int((flagged & (y == 1)).sum()) != target["catches"]:
                    raise ValueError(f"Catch replay differs for {role}/{name}/{budget}")
        cohorts = {"phiusiil_calibration": np.array([r[3].startswith("phiusiil") for r in part]),
                   "phreshphish_calibration": np.array([r[3].startswith("phreshphish/") for r in part])} if role == "calibration" else {
            role.removeprefix("selection_"): y == 0}
        for cohort, mask in cohorts.items():
            mask &= y == 0
            if role == "calibration" and int(mask.sum()) != 18076:
                raise ValueError("Unexpected calibration source count")
            rows = [part[i] for i in np.flatnonzero(mask)]
            results[cohort] = summaries(rows, {name: values[mask] for name, values in scores.items()}, cutoffs)
    with OUT.open("x", encoding="utf-8") as file:
        json.dump({"c9_first_run": metadata(path), "cutoffs": cutoffs, "results": results,
                   "query_definition": "Nonempty query split by ampersand; no key or value retained",
                   "warning_replay_verified": True}, file, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
