import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from rdkit import rdBase
import torch

from chem_ai.chemistry.retrosynthesis_templates import template_candidates
from chem_ai.chemistry.smiles import canonical
from chem_ai.evaluation.confidence import RefusalPolicy, sequence_mean_logprob
from chem_ai.evaluation.ood import TanimotoOODDetector
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    dataset_version,
    rate_metrics,
    save_report,
)
from chem_ai.models.product import UNK
from chem_ai.training.cli import device_for, load_checkpoint, load_rows


def candidate_metrics(prediction, truth, input_product=None):
    if prediction is None or canonical(prediction) is None:
        return {
            "valid": False,
            "exact": False,
            "fragment_recall": 0.0,
            "fragment_precision": 0.0,
            "fragment_f1": 0.0,
            "self_included": False,
        }
    prediction = canonical(prediction)
    truth = canonical(truth)
    predicted_fragments = set(prediction.split("."))
    truth_fragments = set(truth.split("."))
    overlap = predicted_fragments & truth_fragments
    recall = len(overlap) / len(truth_fragments) if truth_fragments else 0.0
    precision = len(overlap) / len(predicted_fragments) if predicted_fragments else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "valid": True,
        "exact": prediction == truth,
        "fragment_recall": recall,
        "fragment_precision": precision,
        "fragment_f1": f1,
        "self_included": bool(input_product is not None and canonical(input_product) in predicted_fragments),
    }


def generate_candidates(model, vocab, saved, source_smiles, device, beam_size):
    ids = vocab.encode(source_smiles)
    if len(ids) > saved["config"]["max_source"] or UNK in ids:
        return None, []
    source = torch.tensor([ids], dtype=torch.long, device=device)
    if beam_size > 1:
        token_lists = model.generate_beam(source, beam_size=beam_size, candidate_count=beam_size)
    else:
        token_lists = [model.generate(source)[0]]
    candidates = []
    for tokens in token_lists:
        decoded = vocab.decode(tokens)
        normalized = canonical(decoded) if decoded else None
        candidates.append(
            {
                "smiles": normalized,
                "raw": decoded,
                "valid": normalized is not None,
                "fragments": len(normalized.split(".")) if normalized else 0,
            }
        )
    return ids, candidates, token_lists


def predict(args):
    device = device_for(args.device)
    model, vocab, saved = load_checkpoint(args.checkpoint, device)
    source_smiles = canonical(args.input)
    if not source_smiles:
        raise ValueError("Invalid product SMILES")
    ids, candidates, token_lists = generate_candidates(
        model,
        vocab,
        saved,
        source_smiles,
        device,
        args.beam_size,
    )
    if ids is None:
        raise ValueError("Input product exceeds trained length or has unseen symbols")
    with torch.inference_mode():
        mean_logprob = sequence_mean_logprob(model, ids, token_lists[0], device)
    template_entries = []
    for item in template_candidates(source_smiles):
        template_entries.append(
            {
                "smiles": item["reactants"],
                "raw": item["reactants"],
                "valid": True,
                "fragments": len(item["reactants"].split(".")),
                "source": "template",
                "rule": item["rule"],
                "rule_label": item["label"],
                "mean_token_logprob": None,
            }
        )
    for candidate in candidates:
        candidate["source"] = "model"
        candidate["mean_token_logprob"] = mean_logprob
    template_smiles = {entry["smiles"] for entry in template_entries}
    candidates = template_entries + [
        candidate for candidate in candidates if candidate["smiles"] not in template_smiles
    ]
    top = candidates[0] if candidates else None
    top_metrics = (
        candidate_metrics(
            top["smiles"] if top else None,
            top["smiles"] if top else "",
            source_smiles,
        )
        if top
        else None
    )
    logprob = mean_logprob
    detector_dir = args.ood_detector or Path(args.checkpoint).parent / "ood_detector"
    policy_path = args.refusal_policy or Path(args.checkpoint).parent / "refusal_policy.json"
    detector = TanimotoOODDetector.load(detector_dir) if detector_dir.exists() else None
    similarity = detector.score(source_smiles) if detector is not None else None
    valid = bool(top and top["valid"])
    if policy_path.exists():
        decision = RefusalPolicy.load(policy_path).decide(valid, similarity, logprob)
        if top and top.get("source") == "template":
            decision["reasons"] = [reason for reason in decision["reasons"] if reason != "low_sequence_confidence"]
            decision["refused"] = bool(decision["reasons"])
    else:
        reasons = []
        if not valid:
            reasons.append("invalid_structure")
        else:
            if top_metrics and top_metrics["self_included"]:
                reasons.append("input_product_in_reactants")
            if detector is not None and similarity is not None and similarity < detector.threshold:
                reasons.append("ood_input")
        decision = {"refused": bool(reasons), "reasons": reasons}
    if valid and top_metrics and top_metrics["self_included"]:
        if "input_product_in_reactants" not in decision["reasons"]:
            decision["reasons"].append("input_product_in_reactants")
        decision["refused"] = True
    condition_path = args.condition_model or Path(args.checkpoint).parent / "condition_model.joblib"
    condition_bundle = None
    condition_predictor = None
    if condition_path.exists():
        from chem_ai.training.condition_retro import load_condition_bundle, predict_conditions

        condition_bundle = load_condition_bundle(condition_path)
        condition_predictor = predict_conditions
    for candidate in candidates:
        candidate["conditions"] = None
        if condition_predictor is not None and candidate.get("valid") and candidate.get("smiles"):
            candidate["conditions"] = condition_predictor(
                condition_bundle,
                source_smiles,
                candidate["smiles"],
                top_k=3,
            )
    conditions = top["conditions"] if top is not None else None
    output = {
        "input_product": source_smiles,
        "reactants": top["smiles"] if valid else None,
        "candidates": candidates,
        "conditions": conditions,
        "valid": valid,
        "self_included": bool(top_metrics["self_included"]) if top_metrics else False,
        "mean_token_logprob": logprob,
        "input_max_train_similarity": similarity,
        "ood_input": (similarity < detector.threshold) if detector is not None else None,
        "refused": decision["refused"],
        "refusal_reasons": decision["reasons"],
        "model_epoch": saved.get("epoch"),
    }
    print(json.dumps(output, ensure_ascii=False))


@torch.inference_mode()
def evaluate(args):
    device = device_for(args.device)
    model, vocab, saved = load_checkpoint(args.checkpoint, device)
    manifest, splits = load_rows(args.data, args.max_examples, args.seed)
    model.eval()
    evaluation = {}
    for split in ("validation", "test"):
        rows = splits[split][: args.max_eval]
        records = []
        predictions = []
        flags = {
            "valid": [],
            "exact": [],
            "topk_exact": [],
            "fragment_count_exact": [],
            "self_included": [],
        }
        recalls, precisions, f1s, topk_recalls = [], [], [], []
        source_groups = {}
        with rdBase.BlockLogs():
            for row in rows:
                rows_predictions = []
                if args.beam_size > 1:
                    token_lists = model.generate_beam(
                        torch.tensor([vocab.encode(row["input"])], device=device),
                        beam_size=args.beam_size,
                        candidate_count=args.beam_size,
                    )
                else:
                    token_lists = [model.generate(torch.tensor([vocab.encode(row["input"])], device=device))[0]]
                for tokens in token_lists:
                    decoded = vocab.decode(tokens)
                    normalized = canonical(decoded) if decoded else None
                    rows_predictions.append(normalized)
                truth = row["product"]
                top = rows_predictions[0] if rows_predictions else None
                metrics = candidate_metrics(top, truth, row["input"])
                truth_fragments = len(canonical(truth).split(".")) if canonical(truth) else 0
                pred_fragments = len(top.split(".")) if top else 0
                flags["valid"].append(metrics["valid"])
                flags["exact"].append(metrics["exact"])
                candidate_list = [candidate for candidate in rows_predictions if candidate is not None]
                topk = candidate_list[: args.beam_size]
                flags["topk_exact"].append(any(candidate == canonical(truth) for candidate in topk))
                topk_recalls.append(
                    max(
                        [candidate_metrics(candidate, truth, row["input"])["fragment_recall"] for candidate in topk],
                        default=0.0,
                    )
                )
                flags["fragment_count_exact"].append(pred_fragments == truth_fragments)
                flags["self_included"].append(metrics["self_included"])
                recalls.append(metrics["fragment_recall"])
                precisions.append(metrics["fragment_precision"])
                f1s.append(metrics["fragment_f1"])
                record = (row.get("source_records") or [{}])[0]
                source = record.get("source") or {}
                source_name = record.get("dataset_name") or source.get("dataset_name") or "unknown"
                source_groups.setdefault(source_name, []).append(metrics["exact"])
                predictions.append(top)
                records.append(
                    PredictionRecord(
                        task="retrosynthesis",
                        input={"product_smiles": row["input"], "group_id": row.get("group_id")},
                        candidates=[
                            {"reactants_smiles": candidate, "rank": rank}
                            for rank, candidate in enumerate(rows_predictions, start=1)
                            if candidate is not None
                        ],
                        model_version=str(args.checkpoint),
                        dataset_version=dataset_version(manifest, split),
                        metadata={
                            "truth_reactants": truth,
                            "valid": metrics["valid"],
                            "exact_match": metrics["exact"],
                            "fragment_recall": metrics["fragment_recall"],
                            "fragment_precision": metrics["fragment_precision"],
                            "fragment_f1": metrics["fragment_f1"],
                            "self_included": metrics["self_included"],
                            "source_dataset": source_name,
                        },
                    ).as_dict()
                )
        count = len(rows)
        summary = {
            "count": count,
            "valid_rate": bootstrap_ci(rate_metrics, flags["valid"], n_boot=500, seed=args.seed),
            "top1_exact_rate": bootstrap_ci(rate_metrics, flags["exact"], n_boot=500, seed=args.seed),
            f"top{args.beam_size}_exact_rate": bootstrap_ci(
                rate_metrics,
                flags["topk_exact"],
                n_boot=500,
                seed=args.seed,
            ),
            "top1_fragment_count_exact_rate": bootstrap_ci(
                rate_metrics,
                flags["fragment_count_exact"],
                n_boot=500,
                seed=args.seed,
            ),
            "self_included_rate": bootstrap_ci(
                rate_metrics,
                flags["self_included"],
                n_boot=500,
                seed=args.seed,
            ),
            "mean_fragment_recall": float(np.mean(recalls)) if recalls else None,
            "mean_fragment_precision": float(np.mean(precisions)) if precisions else None,
            "mean_fragment_f1": float(np.mean(f1s)) if f1s else None,
            f"top{args.beam_size}_mean_fragment_recall": float(np.mean(topk_recalls)) if topk_recalls else None,
            "beam_size": args.beam_size,
            "by_source_dataset": {
                name: {
                    "count": len(values),
                    "top1_exact_rate": float(np.mean(values)),
                }
                for name, values in sorted(source_groups.items())
                if len(values) >= 10
            },
        }
        report = create_report(
            f"ord-retro-v1:retro-transformer:{split}",
            "retrosynthesis",
            str(args.checkpoint),
            dataset_version(manifest, split),
            split,
            summary,
            predictions=records,
            metadata={
                "data": str(args.data),
                "max_eval": args.max_eval,
                "beam_size": args.beam_size,
                "input_definition": "single canonical product SMILES",
                "target_definition": "canonical sorted ORD REACTANT-role component SMILES",
            },
        )
        report_path = save_report(
            args.output or Path(args.checkpoint).parent, report, filename=f"report_retro_{split}.json"
        )
        evaluation[split] = {"summary": summary, "report": str(report_path)}
    output_path = Path(args.output or Path(args.checkpoint).parent) / "retro_evaluation.json"
    output_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint": str(args.checkpoint),
                "data": str(args.data),
                "manifest_revision": manifest.get("revision"),
                "splits": evaluation,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({split: evaluation[split]["summary"] for split in evaluation}, indent=2, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Predict retrosynthesis reactants or evaluate a retro checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", help="Product SMILES for single-query retrosynthesis")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-retro-v1"))
    parser.add_argument("--output", type=Path, help="Directory for evaluation reports")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--max-examples", type=int, default=1000)
    parser.add_argument("--max-eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ood-detector", type=Path)
    parser.add_argument("--refusal-policy", type=Path)
    parser.add_argument("--condition-model", type=Path)
    args = parser.parse_args()
    if args.beam_size < 1:
        parser.error("--beam-size must be positive")
    if args.input is not None:
        predict(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
