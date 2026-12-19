import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
from rdkit import rdBase
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, sha256
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    dataset_version,
    rate_metrics,
    save_report,
)
from chem_ai.models.product import PAD, UNK, ProductTransformer, Vocabulary


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def load_rows(directory, max_examples=0, seed=42, compact=False):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = {}
    sampled_counts = {}
    for split_index, split in enumerate(SPLITS):
        path = directory / f"{split}.jsonl"
        spec = manifest["splits"][split]
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"File hash disagrees with manifest: {path}")
        limit = max_examples if max_examples else spec["count"]
        rng = random.Random(seed + split_index)
        rows = []
        total = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if compact:
                    row = {
                        key: row[key]
                        for key in (
                            "input",
                            "product",
                            "group_id",
                            "source_groups",
                            "strict_split_group",
                            "temporal_split_group",
                        )
                        if key in row
                    }
                total += 1
                if len(rows) < limit:
                    rows.append(row)
                else:
                    index = rng.randrange(total)
                    if index < limit:
                        rows[index] = row
        if total != spec["count"] or not rows:
            raise ValueError(f"Invalid split size: {path}")
        splits[split] = rows
        sampled_counts[split] = {"available": total, "loaded": len(rows)}
    grouping_field = None
    for field in ("strict_split_group", "temporal_split_group"):
        if any(row.get(field) for split in SPLITS for row in splits[split][:1]):
            grouping_field = field
            break
    if grouping_field is not None:
        split_groups = {
            split: {row.get(grouping_field) for row in splits[split] if row.get(grouping_field)} for split in SPLITS
        }
        for index, split in enumerate(SPLITS):
            for other in SPLITS[index + 1 :]:
                if split_groups[split].intersection(split_groups[other]):
                    raise ValueError(f"{grouping_field} groups occur in {split} and {other}")
    else:
        split_groups, split_inputs = {}, {}
        for split in SPLITS:
            split_groups[split] = {
                group
                for row in splits[split]
                for group in (row.get("source_groups") or [row.get("group_id") or row.get("patent")])
                if group
            }
            split_inputs[split] = {row["input"] for row in splits[split]}
        for index, split in enumerate(SPLITS):
            for other in SPLITS[index + 1 :]:
                if split_groups[split].intersection(split_groups[other]):
                    raise ValueError(f"source groups occur in {split} and {other}")
                if split_inputs[split].intersection(split_inputs[other]):
                    raise ValueError(f"inputs occur in {split} and {other}")
    manifest["loaded_examples"] = sampled_counts
    return manifest, splits


def collate(batch):
    source, target = zip(*batch)
    return (
        pad_sequence(source, batch_first=True, padding_value=PAD),
        pad_sequence(target, batch_first=True, padding_value=PAD),
        int(sum(t.numel() - 1 for t in target)),
    )


def batches(rows, vocab, size, shuffle, seed):
    encoded = [tuple(torch.tensor(vocab.encode(row[key])) for key in ("input", "product")) for row in rows]
    return DataLoader(
        encoded,
        batch_size=size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )


def loss(model, source, target):
    logits = model(source, target[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), target[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum")


def train_epoch(model, loader, optimizer, device, amp, scheduler=None):
    model.train()
    total = torch.zeros((), device=device)
    tokens = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for source, target, count in loader:
        source, target = source.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            summed = loss(model, source, target)
        (summed / count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += summed.detach()
        tokens += count
    average = total.item() / tokens
    seconds = time.perf_counter() - started
    if not math.isfinite(average):
        raise ValueError("Nonfinite training loss")
    return {"train_loss": average, "train_seconds": seconds, "train_examples_per_second": len(loader.dataset) / seconds}


@torch.inference_mode()
def evaluate(model, loader, device, vocab=None, beam_size=1):
    model.eval()
    total_loss = torch.zeros((), device=device)
    tokens = valid = exact = topk_exact = 0
    with rdBase.BlockLogs():
        for source, target, count in loader:
            source = source.to(device)
            total_loss += loss(model, source, target.to(device))
            tokens += count
            if vocab is not None:
                truths = target.tolist()
                if beam_size > 1:
                    predictions = [model.generate_beam(row.unsqueeze(0), beam_size, beam_size) for row in source]
                else:
                    predictions = [[raw] for raw in model.generate(source)]
                for candidates, truth in zip(predictions, truths):
                    products = [canonical(vocab.decode(raw)) for raw in candidates]
                    products = [product for product in products if product]
                    truth_product = vocab.decode(truth)
                    valid += bool(products)
                    exact += bool(products) and products[0] == truth_product
                    topk_exact += truth_product in products[:beam_size]
    average = total_loss.item() / tokens
    if not math.isfinite(average):
        raise ValueError("Nonfinite evaluation loss")
    result = {"loss": average}
    if vocab is not None:
        n = len(loader.dataset)
        result.update(
            count=n,
            top1=exact / n,
            valid=valid / n,
            exact_matches=exact,
            valid_count=valid,
            topk=topk_exact / n,
            topk_matches=topk_exact,
            beam_size=beam_size,
        )
    return result


def device_for(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run uv sync and check the NVIDIA driver")
    return torch.device(requested)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_checkpoint(path, model, vocab, config, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"weights": model.state_dict(), "tokens": list(vocab.tokens), "config": config, "epoch": epoch}, temporary
    )
    temporary.replace(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def model_version_for_checkpoint(checkpoint):
    run_path = Path(checkpoint).parent / "run.json"
    if run_path.exists():
        try:
            run_id = json.loads(run_path.read_text(encoding="utf-8")).get("run_id")
            if run_id:
                return run_id
        except (OSError, json.JSONDecodeError):
            pass
    return f"product-checkpoint:{sha256(Path(checkpoint))[:12]}"


def row_source_dataset(row):
    records = row.get("source_records") or []
    if records:
        source = records[0].get("source") or {}
        return source.get("dataset_name") or source.get("dataset") or "unknown"
    return "unknown"


@torch.inference_mode()
def evaluate_predictions(model, rows, vocab, device, batch_size=32, beam_size=1, max_records=0):
    selected = rows[:max_records] if max_records else rows
    loader = batches(selected, vocab, batch_size, False, 0)
    results = []
    index = 0
    with rdBase.BlockLogs():
        for source, target, _ in loader:
            source = source.to(device)
            truths = target.tolist()
            if beam_size > 1:
                predictions = [model.generate_beam(row.unsqueeze(0), beam_size, beam_size) for row in source]
            else:
                predictions = [[raw] for raw in model.generate(source)]
            for candidates, truth in zip(predictions, truths):
                products = [canonical(vocab.decode(raw)) for raw in candidates]
                products = [product for product in products if product]
                truth_product = vocab.decode(truth)
                row = selected[index]
                results.append(
                    {
                        "row": row,
                        "candidates": products,
                        "valid": bool(products),
                        "exact": bool(products) and products[0] == truth_product,
                        "truth": truth_product,
                        "source_dataset": row_source_dataset(row),
                    }
                )
                index += 1
    return results


def write_product_report(
    directory, split, rows, vocab, manifest, model, device, model_version, batch_size=32, beam_size=1, max_records=0
):
    results = evaluate_predictions(
        model,
        rows,
        vocab,
        device,
        batch_size=batch_size,
        beam_size=beam_size,
        max_records=max_records,
    )
    if not results:
        return None
    exact_flags = np.asarray([item["exact"] for item in results], dtype=bool)
    valid_flags = np.asarray([item["valid"] for item in results], dtype=bool)
    grouped = {}
    for item in results:
        grouped.setdefault(item["source_dataset"], []).append(item)
    by_source_dataset = {}
    for group in sorted(grouped):
        items = grouped[group]
        if len(items) < 20:
            continue
        by_source_dataset[group] = {
            "count": len(items),
            "valid": bootstrap_ci(
                rate_metrics,
                np.asarray([item["valid"] for item in items], dtype=bool),
                n_boot=200,
                seed=42,
            ),
            "top1": bootstrap_ci(
                rate_metrics,
                np.asarray([item["exact"] for item in items], dtype=bool),
                n_boot=200,
                seed=42,
            ),
        }
    metrics = {
        "top1": bootstrap_ci(rate_metrics, exact_flags, n_boot=500, seed=42),
        "valid": bootstrap_ci(rate_metrics, valid_flags, n_boot=500, seed=42),
        "beam_size": beam_size,
        "by_source_dataset": by_source_dataset,
    }
    records = []
    for item in results:
        row = item["row"]
        records.append(
            PredictionRecord(
                task="product",
                input={
                    "smiles": row["input"],
                    "group_id": row.get("group_id"),
                    "source_record_ids": [
                        record.get("reaction_id")
                        for record in (row.get("source_records") or [])
                        if record.get("reaction_id")
                    ],
                },
                candidates=[
                    {"smiles": candidate, "rank": rank} for rank, candidate in enumerate(item["candidates"], start=1)
                ],
                model_version=model_version,
                dataset_version=dataset_version(manifest, split),
                metadata={
                    "truth": item["truth"],
                    "valid": item["valid"],
                    "exact_match": item["exact"],
                    "source_dataset": item["source_dataset"],
                },
            ).as_dict()
        )
    report = create_report(
        f"product-ord-full:product-transformer:{split}",
        "product",
        model_version,
        dataset_version(manifest, split),
        split,
        metrics,
        predictions=records,
        metadata={
            "beam_size": beam_size,
            "generation": "beam" if beam_size > 1 else "greedy",
            "evaluated_records": len(results),
            "dataset": {"loaded_examples": manifest.get("loaded_examples")},
        },
    )
    path = save_report(directory, report, filename=f"report_{split}.json")
    return {
        "report": str(path),
        "count": len(results),
        "top1": metrics["top1"]["point"]["rate"],
        "valid": metrics["valid"]["point"]["rate"],
    }


def train(args):
    started_at = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    if args.width % args.heads or args.heads % 2:
        raise ValueError("width must be divisible by heads and heads must be even")
    device = device_for(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    manifest, splits = load_rows(args.data, args.max_examples, args.seed, compact=not args.report_examples)
    saved = None
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        vocab = Vocabulary(saved["tokens"])
        config = saved["config"]
    else:
        vocab = Vocabulary.build(splits["train"])
        config = {
            "size": len(vocab.tokens),
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "max_source": manifest.get("max_source", 256),
            "max_target": manifest.get("max_target", 128),
            "norm_first": args.norm_first,
        }
    eval_test_rows = None
    if args.report_examples:
        validation_rows = (
            splits["validation"][: args.validation_examples] if args.validation_examples else splits["validation"]
        )
        loaders = {
            "train": batches(splits["train"], vocab, args.batch_size, True, args.seed),
            "validation": batches(validation_rows, vocab, args.batch_size, False, args.seed),
            "test": batches(splits["test"], vocab, args.batch_size, False, args.seed),
        }
    else:
        loaders = {}
        for split in SPLITS:
            rows = splits.pop(split)
            if split == "validation" and args.validation_examples:
                rows = rows[: args.validation_examples]
            if split == "test" and args.eval_examples:
                eval_test_rows = rows[: args.eval_examples]
            loaders[split] = batches(rows, vocab, args.batch_size, split == "train", args.seed)
            del rows
    model = ProductTransformer(**config).to(device)
    if saved is not None:
        model.load_state_dict(saved["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = args.epochs * len(loaders["train"])
    warmup_steps = min(args.warmup_steps, total_steps)
    if warmup_steps or args.lr_schedule == "cosine":

        def lr_lambda(step):
            if warmup_steps and step < warmup_steps:
                return (step + 1) / warmup_steps
            if args.lr_schedule != "cosine":
                return 1.0
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / "best.pt"
    start_epoch = int(saved.get("epoch", 0)) if saved is not None else 0
    run = {
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "args": vars(args),
        "model": config,
        "dataset": manifest,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "rdkit": rdBase.rdkitVersion,
        "git_head": git_commit(),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "precision": "bf16-autocast" if amp else "fp32",
        "parameters": sum(p.numel() for p in model.parameters()),
        "resume_from": str(args.resume) if args.resume else None,
        "resume_start_epoch": start_epoch,
    }
    if saved is not None:
        run["resume_initial_validation_loss"] = evaluate(model, loaders["validation"], device)["loss"]
    write_json(args.output / "run.json", run)
    print(json.dumps({key: run[key] for key in ("device", "precision", "parameters")}), flush=True)
    best = float("inf")
    with (args.output / "epochs.jsonl").open("x", encoding="utf-8") as history:
        for offset in range(1, args.epochs + 1):
            epoch = start_epoch + offset
            metrics = train_epoch(model, loaders["train"], optimizer, device, amp, scheduler)
            val = evaluate(model, loaders["validation"], device)["loss"]
            metrics.update(epoch=epoch, validation_loss=val)
            print(json.dumps(metrics), flush=True)
            history.write(json.dumps(metrics) + "\n")
            history.flush()
            if val < best:
                best = val
                best_epoch = epoch
                save_checkpoint(checkpoint, model, vocab, config, epoch)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
    if args.eval_examples:
        if eval_test_rows is not None:
            test_loader = batches(eval_test_rows, vocab, args.batch_size, False, args.seed)
        else:
            test_loader = batches(splits["test"][: args.eval_examples], vocab, args.batch_size, False, args.seed)
    else:
        test_loader = loaders["test"]
    metrics = {
        "best_epoch": best_epoch,
        "best_validation_loss": best,
        "test": evaluate(model, test_loader, device, vocab),
    }
    reports = {}
    if args.report_examples:
        model.eval()
        for split in ("validation", "test"):
            report = write_product_report(
                args.output,
                split,
                splits[split],
                vocab,
                manifest,
                model,
                device,
                run_id,
                batch_size=args.batch_size,
                beam_size=args.beam_size,
                max_records=args.report_examples,
            )
            if report:
                reports[split] = report
        metrics["reports"] = reports
    if device.type == "cuda":
        metrics["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        metrics["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    finished_at = datetime.now(timezone.utc)
    metrics.update(
        {
            "run_id": run_id,
            "finished_at_utc": finished_at.isoformat(),
            "duration_seconds": (finished_at - started_at).total_seconds(),
        }
    )
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def load_checkpoint(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ProductTransformer(**saved["config"]).to(device)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, Vocabulary(saved["tokens"]), saved


def predict(args):
    from chem_ai.evaluation.confidence import RefusalPolicy, sequence_mean_logprob
    from chem_ai.evaluation.ood import TanimotoOODDetector

    device = device_for(args.device)
    model, vocab, saved = load_checkpoint(args.checkpoint, device)
    source = canonical(args.input)
    if not source:
        raise ValueError("Invalid input SMILES")
    ids = vocab.encode(source)
    if len(ids) > saved["config"]["max_source"] or UNK in ids:
        raise ValueError("Input exceeds the trained length or includes an unseen symbol")
    with torch.inference_mode():
        tokens = model.generate(torch.tensor([ids], device=device))[0]
        logprob = sequence_mean_logprob(model, ids, tokens, device)
    guess = vocab.decode(tokens)
    with rdBase.BlockLogs():
        product = canonical(guess) if guess else None
    detector_dir = args.ood_detector or Path(args.checkpoint).parent / "ood_detector"
    policy_path = args.refusal_policy or Path(args.checkpoint).parent / "refusal_policy.json"
    if args.ood_detector and not detector_dir.exists():
        raise FileNotFoundError(f"OOD detector not found: {detector_dir}")
    detector = TanimotoOODDetector.load(detector_dir) if detector_dir.exists() else None
    similarity = detector.score(source) if detector is not None else None
    if policy_path.exists():
        decision = RefusalPolicy.load(policy_path).decide(product is not None, similarity, logprob)
    else:
        reasons = []
        if product is None:
            reasons.append("invalid_structure")
        if detector is not None and similarity is not None and similarity < detector.threshold:
            reasons.append("ood_input")
        decision = {"refused": bool(reasons), "reasons": reasons}
    output = {
        "product": product,
        "valid": product is not None,
        "mean_token_logprob": logprob,
        "input_max_train_similarity": similarity,
        "ood_input": (similarity < detector.threshold) if detector is not None else None,
        "refused": decision["refused"],
        "refusal_reasons": decision["reasons"],
    }
    print(json.dumps(output))


@torch.inference_mode()
def evaluate_checkpoint(args):
    device = device_for(args.device)
    model, vocab, saved = load_checkpoint(args.checkpoint, device)
    manifest, splits = load_rows(args.data, args.max_examples, args.seed, compact=not args.report_examples)
    loaders = {split: batches(rows, vocab, args.batch_size, False, args.seed) for split, rows in splits.items()}
    metrics = {
        "checkpoint": str(args.checkpoint),
        "dataset": manifest,
        "model_epoch": saved.get("epoch"),
        "device": str(device),
    }
    for split in ("validation", "test"):
        metrics[split] = evaluate(model, loaders[split], device, vocab, args.beam_size)
    reports = {}
    if args.report_examples:
        model.eval()
        model_version = model_version_for_checkpoint(args.checkpoint)
        for split in ("validation", "test"):
            report = write_product_report(
                args.output,
                split,
                splits[split],
                vocab,
                manifest,
                model,
                device,
                model_version,
                batch_size=args.batch_size,
                beam_size=args.beam_size,
                max_records=args.report_examples,
            )
            if report:
                reports[split] = report
    metrics["reports"] = reports
    if device.type == "cuda":
        metrics["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        metrics["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "evaluation.json", metrics)
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train or run the reaction product baseline")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-uspto-1976-v1"))
    parser.add_argument("--output", type=Path, default=Path("experiments/product-baseline"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=positive, default=10)
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--width", type=positive, default=128)
    parser.add_argument("--layers", type=positive, default=3)
    parser.add_argument("--heads", type=positive, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument(
        "--norm-first", action="store_true", help="use Pre-LN transformer layers for stable large-model training"
    )
    parser.add_argument("--warmup-steps", type=int, default=0, help="linear learning-rate warmup steps")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="final LR ratio for cosine decay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=positive, default=4)
    parser.add_argument("--max-examples", type=int, default=0, help="per-split reservoir sample; 0 loads every row")
    parser.add_argument(
        "--validation-examples",
        type=int,
        default=0,
        help="limit validation rows evaluated each epoch; 0 uses all loaded validation rows",
    )
    parser.add_argument(
        "--beam-size", type=positive, default=1, help="beam width for checkpoint evaluation; 1 uses greedy decoding"
    )
    parser.add_argument(
        "--report-examples",
        type=int,
        default=500,
        help="records per split for unified evaluation reports; 0 disables reports",
    )
    parser.add_argument(
        "--eval-examples",
        type=int,
        default=0,
        help="limit test rows used for final greedy generation evaluation; 0 uses all",
    )
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="continue training from a checkpoint, reusing its model config, vocabulary and epoch numbering",
    )
    parser.add_argument("--input", help="Dot-separated input SMILES for checkpoint inference")
    parser.add_argument("--ood-detector", type=Path, help="Directory containing OOD detector artifacts")
    parser.add_argument("--refusal-policy", type=Path, help="JSON refusal policy path")
    args = parser.parse_args()
    if args.input is not None and args.checkpoint is None:
        parser.error("--input requires --checkpoint")
    if args.checkpoint is not None:
        if args.input is not None:
            predict(args)
        else:
            evaluate_checkpoint(args)
    else:
        try:
            train(args)
        except torch.cuda.OutOfMemoryError as error:
            parser.exit(1, f"CUDA out of memory: lower --batch-size or use a larger GPU. {error}\n")


if __name__ == "__main__":
    main()
