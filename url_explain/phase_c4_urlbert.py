"""Fit and compare the prespecified Phase C.4 URLBERT candidate."""
import csv
import json
import platform
import time
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.sparse import hstack
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .data import PSL_VERSION, domain_group
from .hybrid_serving import load_hybrid
from .phase_a_dataset_audit import metadata, read_json
from .urls import NORMALIZER_VERSION, normalize_url

BASE = Path("url_explain")
REPORTS = BASE / "reports"
ARTIFACTS = Path("artifacts")
OUTPUT = ARTIFACTS / "phase-c4"
PREFLIGHT = REPORTS / "phase-c4-preflight-v1.json"
TRAIN = REPORTS / "phase-c4-training-v1.json"
RESULT = REPORTS / "phase-c4-comparison-v1.json"
SETTINGS = {"seed": 42, "max_tokens": 512, "epochs": 3, "learning_rate": 2e-5,
            "weight_decay": 0.01, "batch_size": 64, "threads": 6,
            "checkpoint_metric": "grouped development binary log loss",
            "precision": "float32", "pooling": "CLS plus masked mean",
            "batch_order": "seeded shuffle, length sort within windows of 2048, shuffle batches"}


def record(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def verified_training_rows(review):
    manifest = Path(review["row_manifest"]["path"])
    if metadata(manifest) != review["row_manifest"]:
        raise ValueError("Training row manifest changed")
    pointers = {}
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["role"] in {"fit", "development"}:
                if row["source"] != "phiusiil_train":
                    raise ValueError("Unexpected fit/development source")
                index = int(row["source_data_row_1based"])
                if index in pointers:
                    raise ValueError("Duplicate row pointer")
                pointers[index] = row
    source = BASE / "partitions/train.csv"
    if metadata(source) != review["verified_inputs"][source.as_posix()]:
        raise ValueError("Fit source changed")
    rows = defaultdict(list)
    groups = defaultdict(set)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for i, raw in enumerate(csv.DictReader(stream), 1):
            pointer = pointers.pop(i, None)
            if pointer is None:
                continue
            url = normalize_url(raw["url"])
            domain = domain_group(url)
            role = pointer["role"]
            if (sha256(url.encode()).hexdigest() != pointer["normalized_url_sha256"]
                    or sha256(domain.encode()).hexdigest() != pointer["domain_group_sha256"]
                    or raw["label"] != pointer["label"]):
                raise ValueError("Training input differs from verified row")
            rows[role].append((url, int(raw["label"])))
            groups[role].add(domain)
    if pointers or groups["fit"] & groups["development"]:
        raise ValueError("Training pointers or domain exclusions failed")
    for role in ("fit", "development"):
        expected = review["retained"][role]
        if len(groups[role]) != expected["domains"] or len(rows[role]) != expected["rows"]:
            raise ValueError("Training cohort population changed")
    return rows


class URLClassifier(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, dtype=torch.float32,
                                                 attn_implementation="sdpa")
        self.head = nn.Linear(2 * self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return self.head(torch.cat((hidden[:, 0], mean), dim=1)).squeeze(1)


def tokenize(tokenizer, rows):
    urls, labels = zip(*rows)
    sequences = []
    for start in range(0, len(urls), 2048):
        sequences.extend(tokenizer(list(urls[start:start+2048]), truncation=False,
                                   verbose=False, return_attention_mask=False)["input_ids"])
    lengths = [len(tokens) for tokens in sequences]
    limit = SETTINGS["max_tokens"]
    over_limit = [i for i, length in enumerate(lengths) if length > limit]
    for start in range(0, len(over_limit), 256):
        indices = over_limit[start:start+256]
        truncated = tokenizer([urls[i] for i in indices], truncation=True, max_length=limit,
                              return_attention_mask=False)["input_ids"]
        for i, tokens in zip(indices, truncated, strict=True):
            sequences[i] = tokens
    return sequences, torch.tensor(labels, dtype=torch.float32), {
        "rows": len(sequences), "truncated": sum(length > limit for length in lengths),
        "max_original_tokens": max(lengths),
    }


def run_batches(model, tokenizer, dataset, optimizer=None, rng=None):
    tokens, labels, _ = dataset
    batch_size = SETTINGS["batch_size"]
    order = rng.permutation(len(tokens)) if optimizer else np.arange(len(tokens))
    windows = []
    for start in range(0, len(tokens), 2048):
        part = sorted(order[start:start+2048], key=lambda i: len(tokens[i]))
        windows.extend(part[i:i+batch_size] for i in range(0, len(part), batch_size))
    if optimizer:
        rng.shuffle(windows)
    model.train(optimizer is not None)
    scores = np.empty(len(tokens)) if optimizer is None else None
    total_loss = 0.
    for step, indices in enumerate(windows, 1):
        batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = F.binary_cross_entropy_with_logits(logits, labels[indices])
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                scores[indices] = logits.detach().sigmoid().numpy()
        total_loss += float(loss.detach()) * len(indices)
        if optimizer and step % 500 == 0:
            print(f"Fit batches completed: {step:,}/{len(windows):,}", flush=True)
    if not np.isfinite(total_loss) or (scores is not None and not np.isfinite(scores).all()):
        raise ValueError("Nonfinite training or inference result")
    return total_loss / len(tokens), scores


def main():
    from .phase_c3_comparison import evaluate, verified_rows

    if any(path.exists() for path in (PREFLIGHT, TRAIN, RESULT)):
        raise FileExistsError("Phase C.4 evidence already exists")
    started = time.perf_counter()
    review = read_json(REPORTS / "phase-c1-verification-v1.json")
    hybrid_manifest = read_json(ARTIFACTS / "manifest.json")
    checkpoint = ARTIFACTS / hybrid_manifest["encoder_directory"]
    prior = read_json(REPORTS / "phase-c3-comparison-v1.json")
    if (metadata(ARTIFACTS / "manifest.json") != prior["hybrid_manifest"]
            or review["row_manifest"] != prior["row_manifest"]
            or review["readiness"] != "PASS"
            or review["normalizer"] != NORMALIZER_VERSION or review["domain_grouping"] != PSL_VERSION
            or any(n for group in review["intersections"].values() for n in group.values())
            or any(review["hybrid_overlap_after_filtering"].values())):
        raise ValueError("Phase C verification changed")
    for path, expected in hybrid_manifest["checkpoint_sha256"].items():
        if metadata(checkpoint / path)["sha256"] != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
    rows = verified_training_rows(review)
    torch.set_num_threads(SETTINGS["threads"])
    torch.manual_seed(SETTINGS["seed"])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SETTINGS["seed"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    datasets = {role: tokenize(tokenizer, part) for role, part in rows.items()}
    # Compare the local truncation path against the tokenizer on an over-limit sample.
    long_test = "https://example.invalid/" + ("example/" * 1000)
    encoded = tokenize(tokenizer, [(long_test, 0)])[0][0]
    if encoded != tokenizer(long_test, truncation=True, max_length=512)["input_ids"]:
        raise ValueError("Token truncation preflight failed")
    evidence = {
        "settings": SETTINGS, "row_manifest": review["row_manifest"],
        "checkpoint_sha256": hybrid_manifest["checkpoint_sha256"],
        "normalizer": NORMALIZER_VERSION, "domain_grouping": PSL_VERSION,
        "code": metadata(Path(__file__)), "device": "CPU", "platform": platform.platform(),
        "dependencies": {name: version(name) for name in ("torch", "transformers", "tokenizers", "safetensors",
                                                          "numpy", "scipy", "scikit-learn", "catboost")},
        "truncation": {role: data[2] for role, data in datasets.items()},
    }
    record(PREFLIGHT, evidence)
    print("Phase C.4 preflight passed. Starting frozen URLBERT training.", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    weights = OUTPUT / "urlbert-finetuned-v1.safetensors"
    model = URLClassifier(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"],
                                  weight_decay=SETTINGS["weight_decay"])
    epochs = []
    best = float("inf")
    best_epoch = None
    for epoch in range(1, SETTINGS["epochs"] + 1):
        epoch_start = time.perf_counter()
        fit_loss, _ = run_batches(model, tokenizer, datasets["fit"], optimizer, rng)
        dev_loss, _ = run_batches(model, tokenizer, datasets["development"])
        if dev_loss < best:
            best, best_epoch = dev_loss, epoch
            save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, weights)
        epochs.append({"epoch": epoch, "fit_log_loss": fit_loss, "development_log_loss": dev_loss,
                       "seconds": time.perf_counter() - epoch_start})
        print(f"Epoch {epoch}: development log loss {dev_loss:.6f}", flush=True)
    model.load_state_dict(load_file(weights), strict=True)
    restored_loss, _ = run_batches(model, tokenizer, datasets["development"])
    if not np.isclose(best, restored_loss, rtol=0, atol=1e-9):
        raise ValueError("Saved candidate did not reproduce checkpoint selection loss")
    record(TRAIN, {**evidence, "model": metadata(weights), "epochs": epochs, "best_epoch": best_epoch,
                   "development_log_loss": best, "restored_development_log_loss": restored_loss,
                   "preflight_and_fit_seconds": time.perf_counter() - started})

    evaluation_start = time.perf_counter()
    evaluation = verified_rows(review)
    negative_rows = [(url, label) for url, label, _ in evaluation["calibration"] if label == 0]
    calibration = tokenize(tokenizer, negative_rows)
    _, candidate_scores = run_batches(model, tokenizer, calibration)
    if len(candidate_scores) != review["calibration_benign"]:
        raise ValueError("Calibration cohort size changed")
    ordered = np.sort(candidate_scores)[::-1]
    cutoffs = {}
    for budget, info in review["budgets"].items():
        allowance = info["allowance"]
        threshold = float(np.nextafter(ordered[allowance], np.inf))
        warnings = int((ordered >= threshold).sum())
        if warnings > allowance:
            raise ValueError("Calibration warning budget exceeded")
        cutoffs[budget] = {"hybrid": prior["cutoffs"][budget]["hybrid"],
                           "urlbert": {"cutoff": threshold, "warnings": warnings,
                                       "boundary_ties": int((ordered == ordered[allowance]).sum())}}
    hybrid = load_hybrid(ARTIFACTS, hybrid_manifest)
    hybrid.encoder.batch_size = 64
    results, truncation = {}, {"calibration": calibration[2]}
    paired_rng = np.random.default_rng(SETTINGS["seed"])
    for role in ("urlphish_v2", "hannousse_v3"):
        cohort = evaluation[role]
        print(f"Scoring {role} ({len(cohort):,} rows)", flush=True)
        urls = [row[0] for row in cohort]
        eval_data = tokenize(tokenizer, [(url, label) for url, label, _ in cohort])
        truncation[role] = eval_data[2]
        _, candidate = run_batches(model, tokenizer, eval_data)
        embedding = hybrid.scaler.transform(hybrid.encoder.embed(urls))
        hybrid_scores = hybrid.head.predict_proba(hstack((embedding, hybrid.lexical.transform(urls)), format="csr"))[:, 1]
        result = evaluate(cohort, {"hybrid": hybrid_scores, "urlbert": candidate}, cutoffs, paired_rng)
        for segment, values in result.items():
            for budget, data in values["budgets"].items():
                previous = prior["results"][role][segment]["budgets"][budget]["metrics"]["hybrid"]
                if data["metrics"]["hybrid"] != previous:
                    raise ValueError("Historical hybrid warning or catch counts changed")
                for interval in data["domain_clustered_intervals_95"].values():
                    interval["urlbert_minus_hybrid"] = interval.pop("catboost_minus_hybrid")
        results[role] = result
    primary = {role: result["all"]["budgets"]["0.1%"]["metrics"] for role, result in results.items()}
    worst = {name: min(values[name]["recall"] for values in primary.values()) for name in ("hybrid", "urlbert")}
    feasible = {role: values["urlbert"]["warning_rate"] <= .001 for role, values in primary.items()}
    record(RESULT, {"results": results, "cutoffs": cutoffs, "calibration_benign": len(candidate_scores),
                    "truncation": truncation, "training_record": metadata(TRAIN),
                    "phase_c3_reference": metadata(REPORTS / "phase-c3-comparison-v1.json"),
                    "worst_source_recall": worst, "warning_feasible_at_0.1%": feasible,
                    "advances": all(feasible.values()) and worst["urlbert"] > worst["hybrid"],
                    "hannousse_0.01%": "INCONCLUSIVE", "evaluation_seconds": time.perf_counter()-evaluation_start,
                    "deployed_hybrid_cutoff": hybrid.threshold, "bootstrap": prior["bootstrap"]})


if __name__ == "__main__":
    main()
