"""Adapt the local encoder on training rows, with development-only checkpoint selection."""

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from message.data import read_csv, write_json
from message.evaluate import metrics
from message.model import sha256
from message.semantic import ENCODER, FILES, REVISION, SemanticFeatures, semantic_text
from message.train import WEAK_SOURCES, sample_weight


def verify_encoder_training(info, data, manifest):
    data = Path(data)
    expected = {
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
    }
    if not info.get("completed") or any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("Adapted encoder does not match the protected training snapshot")
    if bool(info.get("contact_independent_features")) != bool(
        manifest.get("contact_independent_features")
    ):
        raise ValueError("Adapted encoder preprocessing does not match the training snapshot")
    if manifest.get("contact_independent_features") and info.get(
        "intent_preprocessing_sha256"
    ) != sha256(Path(__file__).with_name("intent_features.py")):
        raise ValueError("Adapted contact-independent encoder code changed")


def validated_data(data):
    data = Path(data)
    manifest = json.loads((data / "splits/manifest.json").read_text())
    if sha256(data / "processed/messages.csv") != manifest["dataset_sha256"]:
        raise ValueError("Encoder processed snapshot changed")
    parts = {
        name: read_csv(data / f"splits/{name}.csv") for name in ["train", "validation", "test"]
    }
    for name, rows in parts.items():
        if sha256(data / f"splits/{name}.csv") != manifest["splits"][name]["sha256"]:
            raise ValueError("Encoder split checksum mismatch")
        if {r["label"] for r in rows} != {"0", "1"}:
            raise ValueError("Encoder requires both classes in every gold split")
        if name != "train" and any(r["source"] in WEAK_SOURCES for r in rows):
            raise ValueError("Weak labels cannot enter encoder gold validation/test")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for key in ["message_id", "group_id"]:
            if {r[key] for r in parts[a]} & {r[key] for r in parts[b]}:
                raise ValueError("Encoder split leakage")
    info = manifest.get("conversation_development", {})
    if info.get("rows"):
        path = data / "development-conversations.csv"
        rows = read_csv(path)
        if sha256(path) != info["sha256"] or len(rows) != info["rows"]:
            raise ValueError("Encoder weak diagnostic changed")
        if any(r["source"] not in WEAK_SOURCES or r["label"] != "0" for r in rows):
            raise ValueError("Invalid encoder weak diagnostic")
        for key in ["message_id", "group_id"]:
            if {r[key] for r in rows} & {r[key] for part in parts.values() for r in part}:
                raise ValueError("Encoder weak diagnostic leakage")
    for path, expected in manifest["evaluation_references"].items():
        if sha256(path) != expected:
            raise ValueError("Encoder protected reference changed")
    return manifest, parts["train"], parts["validation"]


def balanced_weights(rows, policy):
    labels = np.asarray([int(r["label"]) for r in rows])
    confidence = np.asarray([sample_weight(r, policy) for r in rows], dtype=np.float64)
    if not np.isfinite(confidence).all() or (confidence <= 0).any():
        raise ValueError("Invalid encoder confidence weights")
    totals = np.asarray([confidence[labels == label].sum() for label in [0, 1]])
    if (totals <= 0).any():
        raise ValueError("Both weighted classes are required")
    multipliers = totals.sum() / (2 * totals)
    return (confidence * multipliers[labels]).astype(np.float32), {
        "confidence_weighted_class_totals": totals.tolist(),
        "class_multipliers": multipliers.tolist(),
    }


def token_cache(features, texts):
    cache = {
        name: np.zeros((len(texts), 128), dtype=np.int64)
        for name in ["head_ids", "head_mask", "tail_ids", "tail_mask"]
    }
    cache["long"] = np.zeros(len(texts), dtype=bool)
    for start in range(0, len(texts), 256):
        prepare = getattr(features, "encoder_text", lambda text: text)
        clean = [semantic_text(prepare(t)) for t in texts[start : start + 256]]
        lengths = features._tokenizer(
            clean, add_special_tokens=False, truncation=False, verbose=False
        )["input_ids"]
        head = features._tokenizer(
            clean, padding="max_length", truncation=True, max_length=128, return_tensors="np"
        )
        end = start + len(clean)
        cache["head_ids"][start:end] = head["input_ids"]
        cache["head_mask"][start:end] = head["attention_mask"]
        owners = [i for i, ids in enumerate(lengths) if len(ids) > 126]
        if owners:
            tail = features._tail_tokenizer(
                [clean[i] for i in owners],
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="np",
            )
            indices = start + np.asarray(owners)
            cache["long"][indices] = True
            cache["tail_ids"][indices] = tail["input_ids"]
            cache["tail_mask"][indices] = tail["attention_mask"]
    return cache


def cached_embeddings(features, cache, indices):
    import torch
    from torch.nn import functional as functional

    def pool(side, owners):
        ids = torch.as_tensor(cache[side + "_ids"][owners], device=features.device)
        mask = torch.as_tensor(cache[side + "_mask"][owners], device=features.device)
        hidden = features._encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)

    values = pool("head", indices)
    counts = torch.ones((len(indices), 1), device=features.device)
    owners = np.flatnonzero(cache["long"][indices])
    if len(owners):
        where = torch.as_tensor(owners, device=features.device)
        values = values.index_add(0, where, pool("tail", indices[owners]))
        counts.index_fill_(0, where, 2)
    return functional.normalize(values / counts, dim=1, eps=1e-9)


def validation_head(features, head, cache, labels):
    import torch
    from torch.nn import functional as functional

    features._encoder.eval()
    head.eval()
    total, scores = 0.0, []
    with torch.inference_mode():
        for start in range(0, len(labels), 64):
            indices = np.arange(start, min(start + 64, len(labels)))
            logits = head(cached_embeddings(features, cache, indices) * 3)
            target = torch.as_tensor(labels[indices], device=features.device)
            total += float(functional.cross_entropy(logits, target, reduction="sum"))
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    return total / len(labels), metrics(labels, scores, 0.5)


def finetune(data, base, output, epochs=2, batch_size=32, contact_independent=False):
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as functional

    data, base, output = Path(data), Path(base), Path(output)
    if output.exists():
        raise ValueError("Use a fresh encoder output directory")
    if not torch.cuda.is_available():
        raise ValueError("Encoder adaptation requires the configured Colab GPU")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Positive epoch and batch sizes are required")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit source before adapting the encoder")
    manifest, training, development = validated_data(data)
    if bool(manifest.get("contact_independent_features")) != contact_independent:
        raise ValueError("Choose the preprocessing declared by the training manifest")
    parent = json.loads((base / "manifest.json").read_text())
    if (
        parent.get("supervised_training")
        or parent["repository"] != ENCODER
        or parent["revision"] != REVISION
    ):
        raise ValueError("Start from the immutable pinned pretrained encoder")
    for name in FILES:
        if (base / name).is_symlink() or sha256(base / name) != parent["files"][name]:
            raise ValueError("Pretrained encoder asset changed")
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    feature_type = SemanticFeatures
    if contact_independent:
        from message.intent_features import IntentSemanticFeatures

        feature_type = IntentSemanticFeatures
    features = feature_type(str(base), device="cuda")
    features._load()
    features._encoder.requires_grad_(True)
    head = torch.nn.Linear(features._encoder.config.hidden_size, 2).to("cuda")
    train_cache = token_cache(features, [r["text"] for r in training])
    development_cache = token_cache(features, [r["text"] for r in development])
    # Verify that differentiable pooling reproduces the deployed head/tail representation.
    probe = np.unique(np.r_[0, len(training) - 1, np.flatnonzero(train_cache["long"])[:1]])
    with torch.inference_mode():
        cached = cached_embeddings(features, train_cache, probe).cpu().numpy()
    reference = features.embeddings([training[i]["text"] for i in probe])
    if not np.allclose(cached, reference, rtol=0.002, atol=0.0002):
        raise ValueError("Differentiable encoder pooling disagrees with inference")
    labels = np.asarray([int(r["label"]) for r in training])
    dev_labels = np.asarray([int(r["label"]) for r in development])
    weights, weighting = balanced_weights(training, manifest.get("training_weight_policy", {}))
    parameters = list(features._encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": features._encoder.parameters(), "lr": 2e-5},
            {"params": head.parameters(), "lr": 5e-3},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    scaler = torch.amp.GradScaler("cuda")
    total_steps = math.ceil(len(training) / batch_size) * epochs
    warmup_steps = max(1, total_steps // 10)
    output.mkdir(parents=True)
    for name in FILES:
        if name not in {"config.json", "model.safetensors"}:
            shutil.copy2(base / name, output / name)
    plan = {
        "completed": False,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "training_code_sha256": sha256(Path(__file__)),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_manifest_sha256": sha256(data / "splits/manifest.json"),
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "base_manifest_sha256": sha256(base / "manifest.json"),
        "contact_independent_features": contact_independent,
        "intent_preprocessing_sha256": sha256(Path(__file__).with_name("intent_features.py"))
        if contact_independent
        else None,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": 43,
        "encoder_learning_rate": 2e-5,
        "head_learning_rate": 5e-3,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "schedule": "10 percent linear warmup, then linear decay",
        "warmup_steps": warmup_steps,
        "precision": "CUDA float16 autocast with gradient scaling; float32 saved parameters",
        "pooling_inference_max_difference": float(np.max(np.abs(cached - reference))),
        "pooling_probe_count": len(probe),
        "pooling_probe_long_messages": int(train_cache["long"][probe].sum()),
        "checkpoint_selection": "Lowest gold-development head cross-entropy over fixed epochs",
        "validation_threshold": 0.5,
        "test_evaluated": False,
        "external_evaluated": False,
        "training_rows": len(training),
        "development_rows": len(development),
        "weak_labels": "Confidence-weighted training only; never gold validation/test",
        "weighting": weighting,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }
    write_json(output / "training.json", plan)
    history, best_loss, best_epoch, skipped, started = [], float("inf"), None, 0, time.monotonic()
    global_step, successful_steps = 0, 0
    for epoch in range(1, epochs + 1):
        features._encoder.train()
        head.train()
        order = rng.permutation(len(training))
        total_loss, total_weight = 0.0, 0.0
        for step, start in enumerate(range(0, len(order), batch_size), 1):
            indices = order[start : start + batch_size]
            global_step += 1
            multiplier = (
                global_step / warmup_steps
                if global_step <= warmup_steps
                else max(0.0, (total_steps - global_step) / (total_steps - warmup_steps))
            )
            for group, rate in zip(optimizer.param_groups, [2e-5, 5e-3], strict=True):
                group["lr"] = rate * multiplier
            target = torch.as_tensor(labels[indices], device="cuda")
            confidence = torch.as_tensor(weights[indices], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = head(cached_embeddings(features, train_cache, indices) * 3)
                losses = functional.cross_entropy(logits, target, reduction="none")
                loss = (losses * confidence).sum() / confidence.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite encoder training loss")
            scaler.scale(loss).backward()
            if global_step == 1 and not any(
                p.grad is not None for p in features._encoder.parameters()
            ):
                raise ValueError("Encoder parameters did not receive gradients")
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            reduction = scaler.get_scale() < old_scale
            skipped += int(reduction)
            successful_steps += int(not reduction)
            total_loss += float((losses.detach() * confidence).sum())
            total_weight += float(confidence.sum())
            if step % 100 == 0:
                print(
                    json.dumps(
                        {
                            "completed": "encoder_batch",
                            "epoch": epoch,
                            "batch": step,
                            "rows": min(start + batch_size, len(order)),
                        }
                    ),
                    flush=True,
                )
        dev_loss, dev_metrics = validation_head(features, head, development_cache, dev_labels)
        item = {
            "epoch": epoch,
            "training_loss": total_loss / total_weight,
            "development_loss": dev_loss,
            "development_head": dev_metrics,
        }
        history.append(item)
        print(json.dumps({"completed": "encoder_epoch", **item}), flush=True)
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            features._encoder.save_pretrained(output, push_to_hub=False)
            save_file(
                {k: v.detach().contiguous() for k, v in head.state_dict().items()},
                str(output / "training-head.safetensors"),
            )
    if not all(torch.isfinite(p).all() for p in parameters):
        raise ValueError("Nonfinite adapted encoder parameters")
    if successful_steps < 0.99 * total_steps:
        raise ValueError("Too many encoder optimizer steps were skipped")
    plan.update(
        {
            "completed": True,
            "selected_epoch": best_epoch,
            "history": history,
            "gradient_scale_reductions": skipped,
            "successful_optimizer_steps": successful_steps,
            "seconds": time.monotonic() - started,
            "training_head_sha256": sha256(output / "training-head.safetensors"),
        }
    )
    write_json(output / "training.json", plan)
    result = {
        **parent,
        "files": {name: sha256(output / name) for name in FILES},
        "use": "Adapted on recorded training groups; frozen during downstream model selection.",
        "supervised_training": plan,
    }
    write_json(output / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/multilingual-encoder"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--contact-independent", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            finetune(
                args.data,
                args.base,
                args.output,
                args.epochs,
                args.batch_size,
                args.contact_independent,
            ),
            indent=2,
        )
    )
