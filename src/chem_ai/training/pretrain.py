import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler

from chem_ai.datasets.ord import SPLITS, sha256
from chem_ai.models.product import PAD, UNK, ProductTransformer, SPECIAL, Vocabulary
from chem_ai.training.cli import device_for


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def save_checkpoint(path, model, vocab, config, epoch, extra=None):
    payload = {"weights": model.state_dict(), "tokens": list(vocab.tokens), "config": config, "epoch": epoch}
    if extra:
        payload.update(extra)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_molecule_rows(directory, max_examples=0):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Split hash disagrees with manifest: {path}")
        rows = []
        with path.open(encoding="utf-8") as file:
            for line in file:
                rows.append(json.loads(line)["smiles"])
                if max_examples and len(rows) >= max_examples and split == "train":
                    break
        if not rows:
            raise ValueError(f"Empty split: {path}")
        splits[split] = rows
    return manifest, splits


def mask_tokens(ids, mask_probability, rng):
    masked = list(ids)
    positions = list(range(1, len(masked) - 1))
    if not positions or mask_probability <= 0:
        return masked
    chosen = [position for position in positions if rng.random() < mask_probability]
    if not chosen:
        chosen = [rng.choice(positions)]
    for position in chosen:
        masked[position] = UNK
    return masked


def make_collate(vocab, mask_probability, seed, deterministic=False):
    rng = random.Random(seed) if not deterministic else None

    def collate(batch):
        sources = []
        targets = []
        for smiles in batch:
            targets.append(torch.tensor(vocab.encode(smiles), dtype=torch.long))
            row_rng = random.Random(f"{seed}:{smiles}") if deterministic else rng
            sources.append(torch.tensor(mask_tokens(vocab.encode(smiles), mask_probability, row_rng), dtype=torch.long))
        source = pad_sequence(sources, batch_first=True, padding_value=PAD)
        target = pad_sequence(targets, batch_first=True, padding_value=PAD)
        count = int(sum(target_row.numel() - 1 for target_row in targets))
        return source, target, count

    return collate


class BucketedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, seed, bucket_multiplier=8):
        self.batch_size = batch_size
        self.seed = seed
        order = sorted(range(len(lengths)), key=lengths.__getitem__)
        span = batch_size * bucket_multiplier
        self.buckets = [order[index : index + span] for index in range(0, len(order), span)]
        self._len = sum(math.ceil(len(bucket) / batch_size) for bucket in self.buckets)

    def __iter__(self):
        rng = random.Random(self.seed)
        batches = []
        buckets = [list(bucket) for bucket in self.buckets]
        rng.shuffle(buckets)
        for bucket in buckets:
            rng.shuffle(bucket)
            for index in range(0, len(bucket), self.batch_size):
                batches.append(bucket[index : index + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return self._len


def build_vocabulary(manifest, splits, vocab_checkpoint=None, vocab_jsonl=None):
    symbols = set()
    if manifest.get("alphabet"):
        symbols.update(manifest["alphabet"])
    else:
        for rows in splits.values():
            for smiles in rows:
                symbols.update(smiles)
    if vocab_checkpoint:
        saved = torch.load(vocab_checkpoint, map_location="cpu", weights_only=True)
        symbols.update(token for token in saved["tokens"] if len(token) == 1)
    for path in vocab_jsonl or []:
        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                for field in ("input", "product"):
                    value = row.get(field)
                    if value:
                        symbols.update(value)
    return Vocabulary(SPECIAL + tuple(sorted(symbols)))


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
def evaluate(model, loader, device, amp=False):
    model.eval()
    total = torch.zeros((), device=device)
    tokens = 0
    for source, target, count in loader:
        source, target = source.to(device), target.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            total += loss(model, source, target)
        tokens += count
    average = total.item() / tokens
    if not math.isfinite(average):
        raise ValueError("Nonfinite evaluation loss")
    return {"loss": average}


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
    manifest, splits = load_molecule_rows(args.data, args.max_examples)
    saved = None
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        vocab = Vocabulary(saved["tokens"])
        config = saved["config"]
    else:
        vocab = build_vocabulary(manifest, splits, args.vocab_checkpoint, args.vocab_jsonl)
        config = {
            "size": len(vocab.tokens),
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "max_source": args.max_source,
            "max_target": args.max_target,
            "norm_first": args.norm_first,
        }
    train_rows = splits["train"]
    validation_rows = splits["validation"]
    if args.validation_examples:
        validation_rows = validation_rows[: args.validation_examples]
    validation_loader = DataLoader(
        validation_rows,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate(vocab, args.mask_probability, args.seed, deterministic=True),
    )
    test_rows = splits["test"]
    if args.test_examples:
        test_rows = test_rows[: args.test_examples]
    test_loader = DataLoader(
        test_rows,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate(vocab, args.mask_probability, args.seed, deterministic=True),
    )
    model = ProductTransformer(**config).to(device)
    if saved is not None:
        model.load_state_dict(saved["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = args.epochs * math.ceil(len(train_rows) / args.batch_size)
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
        "git_head": git_commit(),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "precision": "bf16-autocast" if amp else "fp32",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "resume_from": str(args.resume) if args.resume else None,
        "resume_start_epoch": start_epoch,
    }
    if saved is not None:
        run["resume_initial_validation_loss"] = evaluate(model, validation_loader, device, amp)["loss"]
    write_json(args.output / "run.json", run)
    print(
        json.dumps(
            {
                "device": run["device"],
                "precision": run["precision"],
                "parameters": run["parameters"],
                "vocab_size": len(vocab.tokens),
                "train_examples": len(train_rows),
                "validation_examples": len(validation_rows),
            }
        ),
        flush=True,
    )
    best = float("inf")
    best_epoch = start_epoch
    with (args.output / "epochs.jsonl").open("x", encoding="utf-8") as history:
        for offset in range(1, args.epochs + 1):
            epoch = start_epoch + offset
            batch_sampler = BucketedBatchSampler(
                [len(smiles) for smiles in train_rows],
                args.batch_size,
                args.seed + epoch,
            )
            train_loader = DataLoader(
                train_rows,
                batch_sampler=batch_sampler,
                collate_fn=make_collate(vocab, args.mask_probability, args.seed + epoch),
            )
            metrics = train_epoch(model, train_loader, optimizer, device, amp, scheduler)
            val = evaluate(model, validation_loader, device, amp)["loss"]
            metrics.update(epoch=epoch, validation_loss=val)
            print(json.dumps(metrics), flush=True)
            history.write(json.dumps(metrics) + "\n")
            history.flush()
            if val < best:
                best = val
                best_epoch = epoch
                save_checkpoint(checkpoint, model, vocab, config, epoch)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
    init_checkpoint = args.output / "init.pt"
    save_checkpoint(
        init_checkpoint,
        model,
        vocab,
        config,
        0,
        extra={"pretrain_epoch": best_epoch, "pretrain_checkpoint": str(checkpoint)},
    )
    metrics = {
        "best_epoch": best_epoch,
        "best_validation_loss": best,
        "test": evaluate(model, test_loader, device, amp),
        "init_checkpoint": str(init_checkpoint),
    }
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


def main():
    parser = argparse.ArgumentParser(description="Pretrain the SMILES encoder-decoder on molecular structures")
    parser.add_argument("--data", type=Path, default=Path("data/splits/molecules-chembl-v1"))
    parser.add_argument("--output", type=Path, default=Path("experiments/molecule-pretrain-44m-v1"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=positive, default=3)
    parser.add_argument("--batch-size", type=positive, default=64)
    parser.add_argument("--width", type=positive, default=512)
    parser.add_argument("--layers", type=positive, default=6)
    parser.add_argument("--heads", type=positive, default=8)
    parser.add_argument("--max-source", type=positive, default=128)
    parser.add_argument("--max-target", type=positive, default=192)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--norm-first", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=positive, default=4)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--validation-examples", type=int, default=5000)
    parser.add_argument("--test-examples", type=int, default=5000)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--vocab-checkpoint", type=Path)
    parser.add_argument("--vocab-jsonl", type=Path, action="append")
    args = parser.parse_args()
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        parser.exit(1, f"CUDA out of memory: lower --batch-size or use a larger GPU. {error}\n")


if __name__ == "__main__":
    main()
