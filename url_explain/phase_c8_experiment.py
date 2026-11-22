"""Execute the frozen Phase C.8 comparison after all shard checks pass."""
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from scipy.sparse import hstack
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from . import phase_c8_splits as splits
from .hybrid_serving import load_hybrid
from .phase_a_dataset_audit import metadata, read_json
from .phase_c3_comparison import evaluate
from .phase_c4_urlbert import SETTINGS, URLClassifier, run_batches, tokenize
from .phase_c7_project import ROOT, REVISION
from .phase_c8_verify_shards import INVENTORY_HASH, STATUS
from .urls import normalize_url

OUT = Path("artifacts/phase-c8")
REPORT = Path("url_explain/reports/phase-c8-comparison-v1.json")
SPLIT_HASH = "9d4429e4ac4e3d550c2ae699bcab0aa98f3c79a99adff75d5d066349521eef8a"


def gate():
    inventory_path = ROOT / "release-train-inventory.json"
    if metadata(inventory_path)["sha256"] != INVENTORY_HASH:
        raise ValueError("Frozen inventory changed")
    inventory = read_json(inventory_path)
    audit = read_json(STATUS)
    if len(inventory) != 56 or audit["status"] != "PASS":
        raise ValueError("Full integrity gate has not passed")
    c7 = read_json(splits.REPORTS / "phase-c7-phreshphish-intake-v1.json")
    frozen = {Path(row["path"]).name: row for row in c7["audited_shards"]}
    for item in inventory:
        name = Path(item["path"]).name
        receipt = read_json(OUT / "integrity" / f"{name}.json")
        projection = metadata(ROOT / "projection" / name)
        expected = {key: frozen[name][key] for key in ("path", "sha256", "bytes")}
        if (projection != expected or receipt != {
            "revision": REVISION, "publisher_sha256": item["lfs"]["oid"],
            "verified_bytes": item["size"], "projection": expected,
            "verified_rows": frozen[name]["rows"],
        }):
            raise ValueError(f"Integrity receipt differs from frozen inputs: {name}")


def verified_plans():
    manifest = OUT / "split-rows-v1.csv"
    if metadata(manifest)["sha256"] != SPLIT_HASH:
        raise ValueError("Split manifest changed")
    with tempfile.TemporaryDirectory() as tmp:
        plans = splits.main(output_root=Path(tmp), report_root=Path(tmp))
        if metadata(Path(tmp) / manifest.name)["sha256"] != SPLIT_HASH:
            raise ValueError("Frozen splits did not reproduce")
    return plans


def inputs(rows):
    return [(row[0], row[1]) for row in rows]


def fit_arm(name, checkpoint, tokenizer, rows, development):
    seed = SETTINGS["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = URLClassifier(checkpoint)
    training = tokenize(tokenizer, inputs(rows))
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"],
                                  weight_decay=SETTINGS["weight_decay"])
    path = OUT / f"urlbert-{name}-v1.safetensors"
    history, best = [], float("inf")
    for epoch in range(1, SETTINGS["epochs"] + 1):
        train_loss, _ = run_batches(model, tokenizer, training, optimizer, rng)
        dev_loss, _ = run_batches(model, tokenizer, development)
        if dev_loss < best:
            best = dev_loss
            save_file({key: value.detach().contiguous() for key, value in model.state_dict().items()}, path)
            best_epoch = epoch
        history.append({"epoch": epoch, "train_log_loss": train_loss, "development_log_loss": dev_loss})
        print(f"{name} epoch {epoch}: {dev_loss:.6f} development log loss", flush=True)
    model.load_state_dict(load_file(path), strict=True)
    return model, {"artifact": metadata(path), "history": history, "best_epoch": best_epoch,
                   "training_coverage": training[2]}


def hybrid_scores(model, rows):
    urls = [row[0] for row in rows]
    embedded = model.scaler.transform(model.encoder.embed(urls))
    return model.head.predict_proba(hstack((embedded, model.lexical.transform(urls)), format="csr"))[:, 1]


def cut(scores, maximum):
    ordered = np.sort(scores)[::-1]
    threshold = float(np.nextafter(ordered[maximum], np.inf))
    return {"cutoff": threshold, "warnings": int((scores >= threshold).sum())}


def main():
    gate()
    plans = verified_plans()
    if REPORT.exists():
        raise FileExistsError("Phase C.8 first comparison already exists")
    artifacts = Path("artifacts")
    manifest_path = artifacts / "manifest.json"
    reference = read_json(splits.REPORTS / "phase-c3-comparison-v1.json")
    if metadata(manifest_path) != reference["hybrid_manifest"]:
        raise ValueError("Frozen hybrid manifest changed")
    manifest = read_json(manifest_path)
    checkpoint = artifacts / manifest["encoder_directory"]
    for name, digest in manifest["checkpoint_sha256"].items():
        if metadata(checkpoint / name)["sha256"] != digest:
            raise ValueError("Checkpoint changed")
    torch.set_num_threads(SETTINGS["threads"])
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    dev = tokenize(tokenizer, inputs(plans["development"]))
    arm_rows = {"control": plans["fit_shared_anchor"] + plans["fit_control_only"],
                "mixture": plans["fit_shared_anchor"] + plans["fit_mixture_only"]}
    for rows in arm_rows.values():
        if len(rows) != 100000 or sum(row[1] for row in rows) != 50000:
            raise ValueError("Training arms must contain 50,000 rows per class")
    training, models = {}, {}
    for name, rows in arm_rows.items():
        models[name], training[name] = fit_arm(name, checkpoint, tokenizer, rows, dev)
    calibration = plans["calibration"]
    if len(calibration) != 36152 or any(row[1] for row in calibration):
        raise ValueError("Shared benign calibration changed")
    cal_data = tokenize(tokenizer, inputs(calibration))
    cal = {name: run_batches(model, tokenizer, cal_data)[1] for name, model in models.items()}
    hybrid = load_hybrid(artifacts, manifest)
    hybrid.encoder.batch_size = 64
    cal["hybrid"] = hybrid_scores(hybrid, calibration)
    cutoffs = {budget: {name: cut(values, cap) for name, values in cal.items()}
               for budget, cap in (("0.1%", 36), ("0.01%", 3))}
    rng = np.random.default_rng(42)
    results, reference = {}, {}
    for cohort in ("urlphish_v2", "hannousse_v3"):
        rows = plans[f"selection_{cohort}"]
        data = tokenize(tokenizer, inputs(rows))
        scores = {name: run_batches(model, tokenizer, data)[1] for name, model in models.items()}
        results[cohort] = evaluate([row[:3] for row in rows], scores, cutoffs, rng)
        ref = hybrid_scores(hybrid, rows)
        reference[cohort] = evaluate([row[:3] for row in rows], {"hybrid": ref, "deployed": ref},
                                    {budget: {"hybrid": points["hybrid"], "deployed": {"cutoff": hybrid.threshold}}
                                     for budget, points in cutoffs.items()}, rng)
        for group in results[cohort].values():
            for budget in group["budgets"].values():
                for metric in budget["domain_clustered_intervals_95"].values():
                    metric["mixture_minus_control"] = metric.pop("catboost_minus_hybrid")
        for group in reference[cohort].values():
            for budget in group["budgets"].values():
                for metric in budget["domain_clustered_intervals_95"].values():
                    metric["deployed_minus_calibrated"] = metric.pop("catboost_minus_hybrid")
    primary = [cohort["all"]["budgets"]["0.1%"]["metrics"] for cohort in results.values()]
    worst = {name: min(cohort[name]["recall"] for cohort in primary) for name in models}
    advance = worst["mixture"] > worst["control"] and all(
        cohort["mixture"]["warning_rate"] <= .001 for cohort in primary
    )
    with REPORT.open("x", encoding="utf-8") as file:
        json.dump({"training": training, "cutoffs": cutoffs, "results": results, "hybrid": reference,
                   "worst_source_recall": worst, "mixture_advances": advance, "split_sha256": SPLIT_HASH,
                   "hannousse_0.01%": "INCONCLUSIVE", "deployed_hybrid_cutoff": hybrid.threshold},
                  file, indent=2, sort_keys=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
