import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

import torch
from torch.nn import functional as F

from chem_ai.models.foundation import SharedChemistryModel, graph_batch
from chem_ai.models.product import PAD, Vocabulary
from chem_ai.training.cli import device_for

SAMPLE_SMILES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN",
    "O=C=O",
    "C1CCCCC1",
    "c1ccncc1",
    "CC(C)O",
]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_ints(text):
    values = [int(item) for item in text.split(",")]
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def make_batch(batch_size, seq_length, vocab_size, device, generator):
    ids = torch.full((batch_size, seq_length), PAD, dtype=torch.long)
    mask = torch.zeros((batch_size, seq_length), dtype=torch.bool)
    for row in range(batch_size):
        length = int(torch.randint(max(2, seq_length // 2), seq_length + 1, (1,), generator=generator))
        values = torch.randint(4, vocab_size, (seq_length,), generator=generator)
        values[0] = 1
        ids[row, :length] = values[:length]
        mask[row, :length] = True
    graph = graph_batch([SAMPLE_SMILES[index % len(SAMPLE_SMILES)] for index in range(batch_size)])
    return {
        "smiles_ids": ids.to(device),
        "smiles_mask": mask.to(device),
        "graph": {key: value.to(device) for key, value in graph.items()},
        "condition_continuous": torch.randn((batch_size, 8), generator=generator).to(device),
        "condition_categorical": torch.randint(0, 64, (batch_size, 3), generator=generator).to(device),
    }


def task_losses(model, batch, batch_size, target_length, vocab_size, device, generator):
    target_ids = torch.randint(1, vocab_size, (batch_size, target_length), generator=generator).to(device)
    product_logits = model(batch, "product", target_ids=target_ids)
    loss_product = F.cross_entropy(product_logits.flatten(0, 1), target_ids.flatten())
    condition = model(batch, "condition")
    condition_labels = torch.randint(0, 2, condition["label_logits"].shape, generator=generator).float().to(device)
    loss_condition = (
        F.binary_cross_entropy_with_logits(condition["label_logits"], condition_labels)
        + F.mse_loss(condition["numeric_mean"], torch.zeros_like(condition["numeric_mean"]))
        + F.mse_loss(condition["numeric_log_scale"], torch.zeros_like(condition["numeric_log_scale"]))
    )
    yield_output = model(batch, "yield")
    yield_target = torch.rand((batch_size,), generator=generator).mul(100).to(device)
    loss_yield = F.l1_loss(yield_output["point"], yield_target) / 100 + yield_output["quantiles"].pow(2).mean() * 0.01
    discovery = model(batch, "discovery")
    discovery_target = torch.rand((batch_size, 3), generator=generator).to(device)
    loss_discovery = F.mse_loss(discovery["scores"], discovery_target)
    return {
        "product": loss_product,
        "condition": loss_condition,
        "yield": loss_yield,
        "discovery": loss_discovery,
    }


def run_config(model, args, device, amp, seq_length, batch_size, vocab_size, config_output):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(args.seed + seq_length + batch_size)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    last_losses = {}
    finite = True
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = make_batch(batch_size, seq_length, vocab_size, device, generator)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                losses = task_losses(model, batch, batch_size, 8, vocab_size, device, generator)
                total = sum(losses.values())
            (total / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        finite &= all(torch.isfinite(loss).item() for loss in losses.values())
        last_losses = {key: float(value.detach()) for key, value in losses.items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    result = {
        "seq_length": seq_length,
        "batch_size": batch_size,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "elapsed_seconds": elapsed,
        "examples_per_second": args.steps * batch_size / elapsed,
        "finite_losses": finite,
        "last_losses": last_losses,
    }
    if device.type == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    config_output.append(result)
    print(json.dumps(result), flush=True)
    return finite


def main():
    parser = argparse.ArgumentParser(description="Smoke test and benchmark the shared multitask chemistry model")
    parser.add_argument("--output", type=Path, default=Path("experiments/multitask-smoke-v1"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seq-lengths", type=parse_ints, default=[32, 64, 128])
    parser.add_argument("--batch-sizes", type=parse_ints, default=[8, 16, 32])
    parser.add_argument("--steps", type=positive, default=3)
    parser.add_argument("--grad-accum", type=positive, default=2)
    parser.add_argument("--d-model", type=positive, default=128)
    parser.add_argument("--layers", type=positive, default=2)
    parser.add_argument("--heads", type=positive, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.d_model % args.heads or args.heads % 2:
        parser.error("--d-model must be divisible by --heads and --heads must be even")
    device = device_for(args.device)
    torch.manual_seed(args.seed)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    vocab = Vocabulary(tuple(["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(set("".join(SAMPLE_SMILES)))))
    config = {
        "vocab_size": len(vocab.tokens),
        "d_model": args.d_model,
        "layers": args.layers,
        "heads": args.heads,
        "max_length": max(args.seq_lengths),
        "max_target": 32,
        "condition_labels": 16,
        "condition_numeric": 2,
    }
    model = SharedChemistryModel(**config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    args.output.mkdir(parents=True)
    measurements = []
    for seq_length in args.seq_lengths:
        for batch_size in args.batch_sizes:
            run_config(model, args, device, amp, seq_length, batch_size, len(vocab.tokens), measurements)
    checkpoint_path = args.output / "shared_smoke.pt"
    torch.save({"weights": model.state_dict(), "config": config}, checkpoint_path)
    reloaded = SharedChemistryModel(**config).to(device)
    reloaded.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["weights"])
    generator = torch.Generator().manual_seed(args.seed)
    batch = make_batch(args.batch_sizes[0], args.seq_lengths[0], len(vocab.tokens), device, generator)
    model.eval()
    reloaded.eval()
    with torch.inference_mode():
        first = model(batch, "discovery")["scores"]
        second = reloaded(batch, "discovery")["scores"]
    roundtrip = float((first - second).abs().max().item())
    result = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "precision": "bf16-autocast" if amp else "fp32",
        "parameters": parameter_count,
        "model_config": config,
        "tasks": ["product", "condition", "yield", "discovery"],
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_roundtrip_max_abs_diff": roundtrip,
        "measurements": measurements,
        "all_losses_finite": all(item["finite_losses"] for item in measurements),
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "run_id",
                    "device",
                    "precision",
                    "parameters",
                    "checkpoint_roundtrip_max_abs_diff",
                    "all_losses_finite",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
