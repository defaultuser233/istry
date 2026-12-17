import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from chem_ai.chemistry.smiles import canonical
from chem_ai.evaluation.ood import TanimotoOODDetector

DEFAULT_OOD_ALPHA = 0.05
DEFAULT_CONFIDENCE_COVERAGE = 0.9


@dataclass
class RefusalPolicy:
    ood_threshold: float
    min_token_logprob: float
    target_confidence_coverage: float = DEFAULT_CONFIDENCE_COVERAGE
    calibration_count: int = 0

    def decide(self, valid, input_similarity, mean_token_logprob):
        reasons = []
        if not valid:
            reasons.append("invalid_structure")
        if input_similarity is None or input_similarity < self.ood_threshold:
            reasons.append("ood_input")
        if mean_token_logprob is None or mean_token_logprob < self.min_token_logprob:
            reasons.append("low_sequence_confidence")
        return {"refused": bool(reasons), "reasons": reasons}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


def calibrate_policy(token_logprobs, valid_flags, ood_threshold, coverage=DEFAULT_CONFIDENCE_COVERAGE):
    token_logprobs = np.asarray(token_logprobs, dtype=float)
    valid_flags = np.asarray(valid_flags, dtype=bool)
    if token_logprobs.size == 0 or token_logprobs.shape != valid_flags.shape:
        raise ValueError("token_logprobs and valid_flags must be non-empty and aligned")
    candidates = token_logprobs[valid_flags] if np.any(valid_flags) else token_logprobs
    finite = candidates[np.isfinite(candidates)]
    if finite.size == 0:
        raise ValueError("No finite token log probabilities for calibration")
    quantile = float(np.quantile(finite, 1.0 - coverage))
    return RefusalPolicy(
        ood_threshold=float(ood_threshold),
        min_token_logprob=quantile,
        target_confidence_coverage=float(coverage),
        calibration_count=int(finite.size),
    )


def candidate_confidence(input_ood_score, ood_threshold, constraint_passed):
    reasons = []
    if input_ood_score is None or input_ood_score < ood_threshold:
        reasons.append("ood_input")
    if not constraint_passed:
        reasons.append("constraint_failed")
    return {"low_confidence": bool(reasons), "reasons": reasons}


def sequence_mean_logprob(model, source_ids, target_ids, device):
    import torch
    from torch.nn import functional as F
    from chem_ai.models.product import PAD

    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    target = torch.tensor([target_ids], dtype=torch.long, device=device)
    if target.size(1) < 2:
        return None
    logits = model(source, target[:, :-1]).float()
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(-1, target[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = target[:, 1:].ne(PAD)
    if not bool(mask.any()):
        return None
    return float(gathered[mask].mean().item())


def calibrate_product_experiment(args):
    import torch
    from rdkit import rdBase
    from chem_ai.models.product import UNK
    from chem_ai.training.cli import device_for, load_checkpoint, load_rows

    device = device_for(args.device)
    model, vocab, saved = load_checkpoint(args.checkpoint, device)
    manifest, splits = load_rows(args.data, args.max_train, args.seed)
    train_rows = splits["train"][: args.max_train]
    validation_rows = splits["validation"][: args.max_validation]
    detector = TanimotoOODDetector(alpha=args.ood_alpha).fit([row["input"] for row in train_rows])
    results = []
    with torch.inference_mode(), rdBase.BlockLogs():
        for row in validation_rows:
            ids = vocab.encode(row["input"])
            if len(ids) > saved["config"]["max_source"] or UNK in ids:
                results.append(
                    {
                        "input": row["input"],
                        "product": None,
                        "valid": False,
                        "mean_token_logprob": None,
                        "input_max_train_similarity": detector.score(row["input"]),
                    }
                )
                continue
            source = torch.tensor([ids], device=device)
            tokens = model.generate(source)[0]
            decoded = vocab.decode(tokens)
            product = canonical(decoded) if decoded else None
            logprob = sequence_mean_logprob(model, ids, tokens, device)
            results.append(
                {
                    "input": row["input"],
                    "product": product,
                    "valid": product is not None,
                    "mean_token_logprob": logprob,
                    "input_max_train_similarity": detector.score(row["input"]),
                }
            )
    logprobs = [item["mean_token_logprob"] for item in results]
    validity = [item["valid"] for item in results]
    policy = calibrate_policy(
        [value if value is not None else -math.inf for value in logprobs],
        validity,
        detector.threshold,
        coverage=args.coverage,
    )
    decisions = [
        policy.decide(item["valid"], item["input_max_train_similarity"], item["mean_token_logprob"]) for item in results
    ]
    refused = [decision["refused"] for decision in decisions]
    args.experiment.mkdir(parents=True, exist_ok=True)
    detector.save(args.experiment / "ood_detector")
    policy.save(args.experiment / "refusal_policy.json")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "dataset_version": manifest.get("revision"),
        "detector": {
            "reference_count": len(detector.reference_smiles),
            "alpha": detector.alpha,
            "threshold": detector.threshold,
            "bits": detector.bits,
            "radius": detector.radius,
        },
        "policy": asdict(policy),
        "validation": {
            "count": len(results),
            "valid": sum(validity),
            "valid_rate": sum(validity) / max(len(results), 1),
            "refused": sum(refused),
            "refusal_rate": sum(refused) / max(len(results), 1),
            "mean_token_logprob_quantiles": {
                "0.05": float(np.quantile([v for v in logprobs if v is not None] or [0.0], 0.05)),
                "0.10": float(np.quantile([v for v in logprobs if v is not None] or [0.0], 0.10)),
                "0.50": float(np.quantile([v for v in logprobs if v is not None] or [0.0], 0.50)),
            },
        },
        "examples": results[:20],
    }
    (args.experiment / "confidence_calibration.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "policy": asdict(policy),
                "validation": summary["validation"],
                "ood_threshold": detector.threshold,
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Fit product OOD detector and refusal confidence policy")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-validation", type=int, default=500)
    parser.add_argument("--coverage", type=float, default=DEFAULT_CONFIDENCE_COVERAGE)
    parser.add_argument("--ood-alpha", type=float, default=DEFAULT_OOD_ALPHA)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.coverage <= 1:
        parser.error("--coverage must be in (0, 1]")
    if not 0 < args.ood_alpha < 1:
        parser.error("--ood-alpha must be in (0, 1)")
    calibrate_product_experiment(args)


if __name__ == "__main__":
    main()
