import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
import uuid

import numpy as np
from ord_schema import datasets
from rdkit import rdBase
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, split_for
from chem_ai.datasets.ord_corpus import parse_reaction
from chem_ai.ingestion.ord import load_or_create_manifest, verify
from chem_ai.models.foundation import SharedChemistryModel, graph_batch
from chem_ai.models.product import BOS, EOS, PAD, SPECIAL, UNK, Vocabulary
from chem_ai.training.cli import device_for, git_commit, load_rows, write_json
from chem_ai.training.condition_baseline import condition_labels, substrate_smiles
from chem_ai.training.yield_baseline import condition_features, read_manifest

CONDITION_FEATURES = 8
QUANTILES = (0.1, 0.5, 0.9)
TASK_DEFAULTS = {
    "product": {"epochs": 4, "learning_rate": 5e-4},
    "condition": {"epochs": 8, "learning_rate": 1e-3},
    "yield": {"epochs": 8, "learning_rate": 1e-3},
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def vocabulary_for(smiles):
    symbols = {char for text in smiles for char in text}
    return Vocabulary(SPECIAL + tuple(sorted(symbols)))


def encode_smiles(vocab, smiles, max_length):
    tokens = vocab.encode(smiles)
    if len(tokens) > max_length:
        return tokens[: max_length - 1] + [EOS]
    return tokens


def make_features(id_sequences, graph_smiles, condition_continuous=None):
    ids = pad_sequence(
        [torch.tensor(tokens, dtype=torch.long) for tokens in id_sequences],
        batch_first=True,
        padding_value=PAD,
    )
    if condition_continuous is None:
        condition_continuous = torch.zeros((len(id_sequences), CONDITION_FEATURES), dtype=torch.float32)
    with rdBase.BlockLogs():
        graph = graph_batch(graph_smiles)
    return {
        "smiles_ids": ids,
        "smiles_mask": ids.ne(PAD),
        "graph": graph,
        "condition_continuous": condition_continuous,
    }


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


def make_loader(items, collate, batch_size, shuffle, seed):
    return DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )


def build_model(args, vocab, condition_labels_count=16):
    config = {
        "vocab_size": len(vocab.tokens),
        "d_model": args.d_model,
        "layers": args.layers,
        "heads": args.heads,
        "max_length": args.max_length,
        "max_target": args.max_target,
        "condition_features": CONDITION_FEATURES,
        "categorical_vocab": 256,
        "condition_labels": condition_labels_count,
        "condition_numeric": 2,
    }
    return SharedChemistryModel(**config), config


def product_loss(model, features, target):
    logits = model(features, "product", target_ids=target[:, :-1])
    labels = target[:, 1:]
    summed = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1), ignore_index=PAD, reduction="sum")
    return summed / labels.ne(PAD).sum().clamp(min=1)


def condition_loss(model, features, target):
    output = model(features, "condition")
    label_loss = F.binary_cross_entropy_with_logits(output["label_logits"], target["labels"])
    mask = target["numeric_mask"].float()
    residual = F.smooth_l1_loss(output["numeric_mean"], target["numeric"], reduction="none", beta=1.0)
    numeric_loss = (residual * mask).sum() / mask.sum().clamp(min=1)
    scale_regularization = output["numeric_log_scale"].pow(2).mean()
    return label_loss + numeric_loss + 0.05 * scale_regularization


def yield_loss(model, features, target):
    output = model(features, "yield")
    normalized = target / 100.0
    point_loss = F.smooth_l1_loss(output["point"], normalized)
    tau = torch.tensor(QUANTILES, device=features["smiles_ids"].device).unsqueeze(0)
    residual = normalized.unsqueeze(1) - output["quantiles"]
    pinball = torch.maximum(tau * residual, (tau - 1) * residual).mean()
    return point_loss + pinball


def product_collate(batch):
    features = make_features([item[1] for item in batch], [item[0] for item in batch])
    target = pad_sequence(
        [torch.tensor(item[2], dtype=torch.long) for item in batch],
        batch_first=True,
        padding_value=PAD,
    )
    return features, target


def condition_collate(batch):
    features = make_features([item["input_ids"] for item in batch], [item["product"] for item in batch])
    return features, {
        "labels": torch.stack([item["labels"] for item in batch]),
        "numeric": torch.stack([item["numeric"] for item in batch]),
        "numeric_mask": torch.stack([item["numeric_mask"] for item in batch]),
        "raw_numeric": torch.stack([item["raw_numeric"] for item in batch]),
    }


def yield_collate(batch):
    features = make_features(
        [item["input_ids"] for item in batch],
        [item["product"] for item in batch],
        torch.stack([item["condition"] for item in batch]),
    )
    target = torch.tensor([item["yield"] for item in batch], dtype=torch.float32)
    return features, target


def prepare_product(args):
    manifest, splits = load_rows(args.data, args.max_examples, args.seed)
    vocab = vocabulary_for(row[key] for row in splits["train"] for key in ("input", "product"))
    items = {}
    truncated = {}
    for split, rows in splits.items():
        limit = args.max_examples if split == "train" else args.max_eval_examples
        rows = rows[:limit]
        encoded = []
        cut = 0
        for row in rows:
            source_ids = vocab.encode(row["input"])
            if len(source_ids) > args.max_length:
                source_ids = source_ids[: args.max_length - 1] + [EOS]
                cut += 1
            encoded.append((row["input"], source_ids, encode_smiles(vocab, row["product"], args.max_target)))
        items[split] = encoded
        truncated[split] = cut
    metadata = {
        "dataset_manifest": manifest,
        "loaded": manifest["loaded_examples"],
        "truncated_inputs": truncated,
        "generation_samples": min(args.max_gen_samples, len(items["validation"]), len(items["test"])),
    }
    return vocab, 16, items, metadata, product_collate, product_loss


def generate_product(model, smiles, ids, vocab, max_target, device, amp):
    source = torch.tensor([ids], dtype=torch.long, device=device)
    with rdBase.BlockLogs():
        graph = {key: value.to(device) for key, value in graph_batch([smiles]).items()}
    features = {
        "smiles_ids": source,
        "smiles_mask": source.ne(PAD),
        "graph": graph,
        "condition_continuous": torch.zeros((1, CONDITION_FEATURES), dtype=torch.float32, device=device),
    }
    target = torch.tensor([[BOS]], dtype=torch.long, device=device)
    tokens = [BOS]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        memory = model.encode(features)
        for _ in range(max_target - 1):
            logits = model.product_head(memory, target)[:, -1].float()
            logits[:, [PAD, BOS, UNK]] = -math.inf
            token = int(logits.argmax(dim=-1).item())
            tokens.append(token)
            if token == EOS:
                break
            target = torch.cat((target, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
    return tokens


@torch.inference_mode()
def evaluate_product(model, loader, vocab, device, amp, max_target, generation_limit):
    model.eval()
    total_loss = 0.0
    batches = 0
    for features, target in loader:
        features = move(features, device)
        target = target.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss = product_loss(model, features, target)
        total_loss += float(loss)
        batches += 1
    result = {"loss": total_loss / max(batches, 1)}
    sample = loader.dataset[:generation_limit]
    valid = exact = 0
    with rdBase.BlockLogs():
        for smiles, ids, truth_ids in sample:
            tokens = generate_product(model, smiles, ids, vocab, max_target, device, amp)
            decoded = vocab.decode(tokens)
            prediction = canonical(decoded) if decoded else None
            truth = canonical(vocab.decode(truth_ids))
            valid += bool(prediction)
            exact += bool(prediction) and prediction == truth
    count = len(sample)
    if count:
        result.update(
            count=count,
            valid=valid / count,
            valid_count=valid,
            top1=exact / count,
            exact_matches=exact,
        )
    return result


def load_condition_items(args):
    manifest = load_or_create_manifest(args.source_manifest)
    entry = next(item for item in manifest["files"] if item["path"] == args.parquet_path)
    path = args.raw_dir / Path(entry["path"]).relative_to("data")
    if not verify(path, entry):
        raise ValueError(f"Raw ORD file verification failed: {path}")
    view = datasets.load_dataset(path)
    items = []
    with rdBase.BlockLogs():
        for reaction in view.reactions:
            solvents, catalysts, temperature, reaction_time = condition_labels(reaction)
            if not solvents and not catalysts and temperature is None and reaction_time is None:
                continue
            reason, row = parse_reaction(reaction, args.dataset_id, args.dataset_name, entry["path"], 256, 128)
            if reason:
                continue
            substrate = substrate_smiles(reaction)
            if substrate is None:
                continue
            items.append(
                {
                    "split": split_for(f"pair:{substrate}|{row['product']}", args.seed),
                    "input": f"{substrate}.{row['product']}",
                    "product": row["product"],
                    "solvents": solvents,
                    "catalysts": catalysts,
                    "temperature": temperature,
                    "time_hours": reaction_time,
                }
            )
    return items, manifest, entry


def transformed_numeric(item):
    temperature = item["temperature"]
    hours = item["time_hours"]
    time_value = math.log1p(hours) if hours is not None and hours >= 0 else None
    return [temperature, time_value]


def prepare_condition(args):
    items, manifest, entry = load_condition_items(args)
    vocab = vocabulary_for(item["input"] for item in items)
    train = [item for item in items if item["split"] == "train"]
    solvent_counts = Counter(label for item in train for label in item["solvents"])
    catalyst_counts = Counter(label for item in train for label in item["catalysts"])
    solvent_labels = [
        label for label, count in solvent_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    catalyst_labels = [
        label for label, count in catalyst_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    labels = solvent_labels + catalyst_labels
    if not labels:
        raise ValueError("No repeated condition labels")
    label_index = {label: index for index, label in enumerate(labels)}

    train_numeric = [transformed_numeric(item) for item in train]
    stats = []
    for column in range(2):
        values = [row[column] for row in train_numeric if row[column] is not None and math.isfinite(row[column])]
        if not values:
            stats.append({"count": 0, "mean": 0.0, "std": 1.0})
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        if not math.isfinite(std) or std < 1e-6:
            std = 1.0
        stats.append({"count": len(values), "mean": mean, "std": std})

    splits = {}
    truncated = {}
    for split in SPLITS:
        rows = [item for item in items if item["split"] == split]
        encoded = []
        cut = 0
        for item in rows:
            ids = vocab.encode(item["input"])
            if len(ids) > args.max_length:
                ids = ids[: args.max_length - 1] + [EOS]
                cut += 1
            label_vector = torch.zeros((len(labels),), dtype=torch.float32)
            for label in (*item["solvents"], *item["catalysts"]):
                if label in label_index:
                    label_vector[label_index[label]] = 1.0
            numeric = torch.zeros((2,), dtype=torch.float32)
            numeric_mask = torch.zeros((2,), dtype=torch.bool)
            raw_numeric = torch.full((2,), float("nan"), dtype=torch.float32)
            for column, value in enumerate(transformed_numeric(item)):
                if value is None or not math.isfinite(value):
                    continue
                standardized = (value - stats[column]["mean"]) / stats[column]["std"]
                numeric[column] = float(np.clip(standardized, -5.0, 5.0))
                numeric_mask[column] = True
                raw_numeric[column] = item["temperature"] if column == 0 else item["time_hours"]
            encoded.append(
                {
                    "input_ids": ids,
                    "product": item["product"],
                    "labels": label_vector,
                    "numeric": numeric,
                    "numeric_mask": numeric_mask,
                    "raw_numeric": raw_numeric,
                }
            )
        splits[split] = encoded
        truncated[split] = cut
    metadata = {
        "dataset": {
            "path": entry["path"],
            "dataset_id": args.dataset_id,
            "dataset_name": args.dataset_name,
            "source_revision": manifest["revision"],
            "total_condition_examples": len(items),
        },
        "loaded": {split: len(splits[split]) for split in SPLITS},
        "truncated_inputs": truncated,
        "label_vocab": {"solvents": solvent_labels, "catalysts_or_reagents": catalyst_labels},
        "numeric_stats": {"temperature": stats[0], "time_hours_log1p": stats[1]},
        "numeric_standardized_clip": [-5.0, 5.0],
        "input_boundary": "reactant-role substrates plus target product; reagents, catalysts and solvents excluded from input",
    }
    return (
        vocab,
        len(labels),
        splits,
        metadata,
        condition_collate,
        condition_loss,
        (
            solvent_labels,
            catalyst_labels,
            stats,
        ),
    )


@torch.inference_mode()
def condition_predictions(model, loader, device, amp):
    model.eval()
    probabilities, means, truth, masks, raw = [], [], [], [], []
    for features, target in loader:
        features = move(features, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            output = model(features, "condition")
        probabilities.append(torch.sigmoid(output["label_logits"].float()).cpu())
        means.append(output["numeric_mean"].float().cpu())
        truth.append(target["labels"].cpu())
        masks.append(target["numeric_mask"].cpu())
        raw.append(target["raw_numeric"].cpu())
    return (
        torch.cat(probabilities).numpy(),
        torch.cat(truth).numpy(),
        torch.cat(means).numpy(),
        torch.cat(masks).numpy(),
        torch.cat(raw).numpy(),
    )


def select_condition_threshold(probabilities, y_true):
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.arange(0.05, 0.96, 0.05):
        y_pred = (probabilities >= threshold).astype(np.int8)
        score = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        if score > best_score:
            best_score = score
            best_threshold = float(round(threshold, 2))
    return best_threshold


def condition_report(
    probabilities, y_true, means, masks, raw, solvent_labels, catalyst_labels, stats, top_k, threshold
):
    y_pred = (probabilities >= threshold).astype(np.int8)
    result = {
        "count": int(len(y_true)),
        "label_threshold": float(threshold),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    solvent_count = len(solvent_labels)
    for name, start, end in (
        ("solvent", 0, solvent_count),
        ("catalyst_or_reagent", solvent_count, solvent_count + len(catalyst_labels)),
    ):
        group_probabilities = probabilities[:, start:end]
        group_truth = y_true[:, start:end]
        hits = []
        for row in range(len(group_truth)):
            if group_truth[row].sum() == 0:
                continue
            order = np.argsort(-group_probabilities[row])[:top_k]
            hits.append(bool(group_truth[row, order].sum() > 0))
        result[name] = {
            "rows_with_truth": int((group_truth.sum(axis=1) > 0).sum()),
            f"top{top_k}_hit": float(np.mean(hits)) if hits else None,
        }
    numeric = {}
    for column, name in ((0, "temperature"), (1, "time_hours")):
        valid = masks[:, column]
        values = means[valid, column] * stats[column]["std"] + stats[column]["mean"]
        if column == 1:
            values = np.maximum(np.expm1(np.clip(values, -20, 20)), 0.0)
        targets = raw[valid, column]
        if len(targets) == 0:
            numeric[name] = {"count": 0}
            continue
        numeric[name] = {
            "count": int(len(targets)),
            "mae": float(mean_absolute_error(targets, values)),
            "rmse": float(math.sqrt(np.mean((targets - values) ** 2))),
            "r2": float(r2_score(targets, values)) if len(targets) > 1 else None,
        }
    result["numeric"] = numeric
    return result


def load_yield_examples(directory, split, limit, seed):
    path = directory / f"{split}.jsonl"
    rng = random.Random(seed + SPLITS.index(split))
    reservoir = []
    total = 0
    with path.open(encoding="utf-8") as file, rdBase.BlockLogs():
        for line in file:
            row = json.loads(line)
            for source in row.get("source_records", []):
                outcome = source.get("outcome") or {}
                for measurement in outcome.get("yields", []):
                    value = measurement.get("value")
                    if value is None:
                        continue
                    value = float(value)
                    if not math.isfinite(value) or not 0 <= value <= 100:
                        continue
                    condition = condition_features(source)
                    if condition.shape[0] < CONDITION_FEATURES:
                        condition = np.concatenate(
                            (condition, np.zeros(CONDITION_FEATURES - condition.shape[0], dtype=np.float32))
                        )
                    item = {
                        "input": row["input"],
                        "product": row["product"],
                        "condition": condition.astype(np.float32),
                        "yield": value,
                    }
                    total += 1
                    if len(reservoir) < limit:
                        reservoir.append(item)
                    else:
                        index = rng.randrange(total)
                        if index < limit:
                            reservoir[index] = item
    if not reservoir:
        raise ValueError(f"No valid yield measurements in {path}")
    return reservoir, total


def prepare_yield(args):
    manifest = read_manifest(args.data)
    raw = {}
    available = {}
    for split, limit in (
        ("train", args.max_examples),
        ("validation", args.max_eval_examples),
        ("test", args.max_eval_examples),
    ):
        raw[split], available[split] = load_yield_examples(args.data, split, limit, args.seed)
    vocab = vocabulary_for(f"{item['input']}.{item['product']}" for item in raw["train"])
    numeric_columns = 3
    stats = []
    train_conditions = np.stack([item["condition"] for item in raw["train"]])
    for column in range(numeric_columns):
        present = train_conditions[:, column + numeric_columns] > 0.5
        values = train_conditions[present, column]
        if len(values) < 2:
            stats.append({"count": int(len(values)), "mean": 0.0, "std": 1.0})
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        if not math.isfinite(std) or std < 1e-6:
            std = 1.0
        stats.append({"count": int(len(values)), "mean": mean, "std": std})

    splits = {}
    truncated = {}
    for split, rows in raw.items():
        encoded = []
        cut = 0
        for item in rows:
            ids = vocab.encode(f"{item['input']}.{item['product']}")
            if len(ids) > args.max_length:
                ids = ids[: args.max_length - 1] + [EOS]
                cut += 1
            condition = item["condition"].copy()
            for column in range(numeric_columns):
                if condition[column + numeric_columns] > 0.5:
                    condition[column] = (condition[column] - stats[column]["mean"]) / stats[column]["std"]
                else:
                    condition[column] = 0.0
            encoded.append(
                {
                    "input_ids": ids,
                    "product": item["product"],
                    "condition": torch.tensor(condition, dtype=torch.float32),
                    "yield": item["yield"],
                }
            )
        splits[split] = encoded
        truncated[split] = cut
    metadata = {
        "dataset_manifest": manifest,
        "available_measurements": available,
        "loaded": {split: len(splits[split]) for split in SPLITS},
        "truncated_inputs": truncated,
        "condition_feature_stats": {
            "temperature_celsius": stats[0],
            "pressure_bar": stats[1],
            "reaction_time_seconds": stats[2],
        },
    }
    return vocab, 16, splits, metadata, yield_collate, yield_loss


@torch.inference_mode()
def evaluate_yield(model, loader, device, amp):
    model.eval()
    points, quantiles, targets = [], [], []
    for features, target in loader:
        features = move(features, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            output = model(features, "yield")
        points.append(output["point"].float().cpu())
        quantiles.append(output["quantiles"].float().cpu())
        targets.append(target.cpu())
    prediction = np.clip(torch.cat(points).numpy() * 100.0, 0.0, 100.0)
    raw_quantiles = np.sort(torch.cat(quantiles).numpy() * 100.0, axis=1)
    truth = torch.cat(targets).numpy()
    correlation = spearmanr(truth, prediction).statistic
    lower = raw_quantiles[:, 0]
    upper = raw_quantiles[:, -1]
    return {
        "count": int(len(truth)),
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(math.sqrt(np.mean((truth - prediction) ** 2))),
        "r2": float(r2_score(truth, prediction)),
        "spearman": float(correlation) if math.isfinite(correlation) else None,
        "interval_10_90_coverage": float(np.mean((truth >= lower) & (truth <= upper))),
        "interval_10_90_mean_width": float(np.mean(upper - lower)),
    }


@torch.inference_mode()
def evaluate_loss(model, loader, loss_fn, device, amp):
    model.eval()
    total = 0.0
    batches = 0
    for features, target in loader:
        features = move(features, device)
        target = move(target, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss = loss_fn(model, features, target)
        total += float(loss)
        batches += 1
    return total / max(batches, 1)


def fit(
    args,
    model,
    model_config,
    vocab,
    task,
    checkpoint_metadata,
    train_loader,
    validation_loader,
    loss_fn,
    device,
    amp,
    output,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    checkpoint = output / "best.pt"
    best = float("inf")
    best_epoch = 0
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        batches = 0
        for features, target in train_loader:
            features = move(features, device)
            target = move(target, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model, features, target)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        validation_loss = evaluate_loss(model, validation_loader, loss_fn, device, amp)
        seconds = time.perf_counter() - started
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(batches, 1),
            "validation_loss": validation_loss,
            "seconds": seconds,
            "examples_per_second": len(train_loader.dataset) / seconds,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_loss < best:
            best = validation_loss
            best_epoch = epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "weights": model.state_dict(),
                    "config": model_config,
                    "tokens": list(vocab.tokens),
                    "task": task,
                    "epoch": epoch,
                    "metadata": checkpoint_metadata,
                },
                temporary,
            )
            temporary.replace(checkpoint)
    return history, best, best_epoch


def run(args):
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    if args.d_model % args.heads or args.heads % 2:
        raise ValueError("--d-model must be divisible by --heads and --heads must be even")
    device = device_for(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    if args.task in TASK_DEFAULTS:
        for key, value in TASK_DEFAULTS[args.task].items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    args.output.mkdir(parents=True, exist_ok=False)

    if args.task == "product":
        prepared = prepare_product(args)
        vocab, label_count, items, metadata, collate, loss_fn = prepared
        extra = None
    elif args.task == "condition":
        prepared = prepare_condition(args)
        vocab, label_count, items, metadata, collate, loss_fn, extra = prepared
    else:
        prepared = prepare_yield(args)
        vocab, label_count, items, metadata, collate, loss_fn = prepared
        extra = None

    model, config = build_model(args, vocab, label_count)
    model = model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    run_info = {
        "run_id": run_id,
        "task": args.task,
        "started_at_utc": started.isoformat(),
        "args": vars(args),
        "model": config,
        "parameters": parameter_count,
        "python_version": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "rdkit": rdBase.rdkitVersion,
        "git_head": git_commit(),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "precision": "bf16-autocast" if amp else "fp32",
        "dataset": metadata,
    }
    write_json(args.output / "run.json", run_info)

    train_loader = make_loader(items["train"], collate, args.batch_size, True, args.seed)
    validation_loader = make_loader(items["validation"], collate, args.batch_size, False, args.seed)
    test_loader = make_loader(items["test"], collate, args.batch_size, False, args.seed)
    history, best_loss, best_epoch = fit(
        args,
        model,
        config,
        vocab,
        args.task,
        metadata,
        train_loader,
        validation_loader,
        loss_fn,
        device,
        amp,
        args.output,
    )
    saved = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"])
    model.eval()

    metrics = {
        "run_id": run_id,
        "task": args.task,
        "started_at_utc": started.isoformat(),
        "args": vars(args),
        "model": config,
        "parameters": parameter_count,
        "device": run_info["device"],
        "precision": run_info["precision"],
        "dataset": metadata,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": history,
    }
    if args.task == "product":
        metrics["validation"] = evaluate_product(
            model,
            validation_loader,
            vocab,
            device,
            amp,
            args.max_target,
            args.max_gen_samples,
        )
        metrics["test"] = evaluate_product(
            model,
            test_loader,
            vocab,
            device,
            amp,
            args.max_target,
            args.max_gen_samples,
        )
    elif args.task == "condition":
        solvent_labels, catalyst_labels, stats = extra
        validation_predictions = condition_predictions(model, validation_loader, device, amp)
        threshold = select_condition_threshold(validation_predictions[0], validation_predictions[1])
        metrics["validation"] = condition_report(
            *validation_predictions,
            solvent_labels,
            catalyst_labels,
            stats,
            args.top_k,
            threshold,
        )
        test_predictions = condition_predictions(model, test_loader, device, amp)
        metrics["test"] = condition_report(
            *test_predictions,
            solvent_labels,
            catalyst_labels,
            stats,
            args.top_k,
            threshold,
        )
        metrics["label_threshold_selected_on_validation"] = threshold
    else:
        metrics["validation"] = evaluate_yield(model, validation_loader, device, amp)
        metrics["test"] = evaluate_yield(model, test_loader, device, amp)
    if device.type == "cuda":
        metrics["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        metrics["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    finished = datetime.now(timezone.utc)
    metrics["finished_at_utc"] = finished.isoformat()
    metrics["duration_seconds"] = (finished - started).total_seconds()
    write_json(args.output / "metrics.json", metrics)
    print(
        json.dumps(
            {
                "run_id": run_id,
                "task": args.task,
                "parameters": parameter_count,
                "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
                "test": metrics["test"],
                "duration_seconds": metrics["duration_seconds"],
            },
            indent=2,
            default=str,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train single-task heads of the shared chemistry encoder on real ORD data"
    )
    parser.add_argument("--task", choices=("product", "condition", "yield"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=positive, default=None)
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--d-model", type=positive, default=128)
    parser.add_argument("--layers", type=positive, default=2)
    parser.add_argument("--heads", type=positive, default=4)
    parser.add_argument("--max-length", type=positive, default=256)
    parser.add_argument("--max-target", type=positive, default=128)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=positive, default=20000)
    parser.add_argument("--max-eval-examples", type=positive, default=2000)
    parser.add_argument("--max-gen-samples", type=positive, default=100)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--parquet-path", default="data/d9/ord_dataset-d92976309c3a48a3a64a4cf5e7048086.parquet")
    parser.add_argument("--dataset-id", default="ord_dataset-d92976309c3a48a3a64a4cf5e7048086")
    parser.add_argument("--dataset-name", default="39k HTE dataset from Pfizer")
    parser.add_argument("--top-labels", type=positive, default=10)
    parser.add_argument("--min-label-count", type=positive, default=20)
    parser.add_argument("--top-k", type=positive, default=5)
    args = parser.parse_args()
    try:
        run(args)
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(1, f"CUDA out of memory: lower --batch-size or use a larger GPU. {error}\n")


if __name__ == "__main__":
    main()
