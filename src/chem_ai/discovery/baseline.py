import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
import torch

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import sha256
from chem_ai.evaluation.confidence import candidate_confidence
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    dataset_version,
    rate_metrics,
    save_report,
)
from chem_ai.evaluation.ood import TanimotoOODDetector
from chem_ai.models.product import UNK
from chem_ai.training.cli import device_for, load_checkpoint, load_rows

FEATURE_SIZE = 2048
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FEATURE_SIZE)
REVIEW_COLUMNS = [
    "query_index",
    "input",
    "candidate_product",
    "generator",
    "generation_status",
    "valid",
    "constraint_passed",
    "known_reaction_match",
    "nearest_neighbor_similarity",
    "max_train_product_tanimoto",
    "novelty_score",
    "input_ood_score",
    "input_ood",
    "candidate_ood_score",
    "low_confidence",
    "refusal_reasons",
    "review_status",
    "experiment_status",
]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def fingerprint(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return FINGERPRINT.GetFingerprintAsNumPy(molecule).astype(np.float32), molecule


def tanimoto_matrix(left, right):
    intersection = left @ right.T
    left_sum = left.sum(axis=1, keepdims=True)
    right_sum = right.sum(axis=1, keepdims=True).T
    union = left_sum + right_sum - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def tanimoto_one(left, right):
    intersection = float(np.dot(left, right))
    union = float(left.sum() + right.sum() - intersection)
    return intersection / union if union > 0 else 0.0


def element_set(molecule):
    return {atom.GetSymbol() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1}


def check_constraints(output_molecule, input_molecules):
    elements = element_set(output_molecule)
    input_elements = {symbol for molecule in input_molecules for symbol in element_set(molecule)}
    heavy_atoms = output_molecule.GetNumHeavyAtoms()
    formal_charge = Chem.GetFormalCharge(output_molecule)
    same_as_input = any(
        Chem.MolToSmiles(output_molecule, canonical=True) == Chem.MolToSmiles(molecule, canonical=True)
        for molecule in input_molecules
    )
    passed = bool(heavy_atoms > 0 and elements <= input_elements and not same_as_input and abs(formal_charge) <= 4)
    return passed, {
        "heavy_atoms": heavy_atoms,
        "formal_charge": int(formal_charge),
        "new_elements": sorted(elements - input_elements),
        "same_as_input": same_as_input,
    }


def rate_block(flags, seed, n_boot=500):
    if not flags:
        return {"point": {"count": 0, "count_true": 0, "rate": 0.0}, "confidence": 0.95, "n_boot": 0, "intervals": {}}
    return bootstrap_ci(rate_metrics, np.asarray(flags, dtype=bool), n_boot=n_boot, seed=seed)


def add_candidate(candidates, product, generator, neighbor_similarity, seen):
    if not product or product in seen:
        return
    seen.add(product)
    candidates.append(
        {
            "product": product,
            "generator": generator,
            "nearest_neighbor_similarity": neighbor_similarity,
        }
    )


def generate_model_candidates(model, vocab, saved, source, device, beam_size):
    ids = vocab.encode(source)
    if len(ids) > saved["config"]["max_source"] or UNK in ids:
        return [], 0
    tokens = model.generate_beam(torch.tensor([ids], device=device), beam_size=beam_size, candidate_count=beam_size)
    products = []
    invalid = 0
    with rdBase.BlockLogs():
        for token_ids in tokens:
            decoded = vocab.decode(token_ids)
            product = canonical(decoded) if decoded else None
            if product:
                products.append(product)
            else:
                invalid += 1
    return products, invalid


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    manifest, splits = load_rows(args.data, args.max_train, args.seed)
    train_rows = splits["train"]
    query_rows = splits["test"][: args.max_query]
    if not train_rows or not query_rows:
        raise ValueError("Training and query sets must be non-empty")

    with rdBase.BlockLogs():
        train_prepared = []
        for row in train_rows:
            input_value = fingerprint(row["input"])
            product_value = fingerprint(row["product"])
            if input_value is None or product_value is None:
                continue
            train_prepared.append((row, input_value[0], product_value[0]))
    if not train_prepared:
        raise ValueError("No fingerprintable training reactions")
    train_input = np.stack([item[1] for item in train_prepared])
    train_product = np.stack([item[2] for item in train_prepared])
    known_by_input = {}
    for row, _, _ in train_prepared:
        known_by_input.setdefault(row["input"], row["product"])
    input_detector = TanimotoOODDetector(alpha=args.ood_alpha).fit_fingerprints(
        train_input,
        [item[0]["input"] for item in train_prepared],
    )
    product_detector = TanimotoOODDetector(alpha=args.ood_alpha).fit_fingerprints(
        train_product,
        [item[0]["product"] for item in train_prepared],
    )

    model = vocab = saved = None
    device = None
    if args.checkpoint is not None:
        device = device_for(args.device)
        model, vocab, saved = load_checkpoint(args.checkpoint, device)

    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    review_rows = []
    query_metrics = []
    total_candidates = total_valid = total_constraint = total_novel = total_generated = invalid_model = 0
    nearest_similarities = []
    all_valid_similarity = []

    with rdBase.BlockLogs():
        for query_index, row in enumerate(query_rows):
            query_value = fingerprint(row["input"])
            if query_value is None:
                continue
            query_fp, query_mol = query_value
            similarities = tanimoto_matrix(query_fp[None, :], train_input)[0]
            order = np.argsort(-similarities)[: args.neighbors]
            nearest_similarity = float(similarities[order[0]])
            nearest_similarities.append(nearest_similarity)
            query_ood_score = input_detector.score_fingerprint(query_fp)
            input_fragments = []
            for fragment in row["input"].split("."):
                mol = Chem.MolFromSmiles(fragment)
                if mol is not None:
                    input_fragments.append(mol)
            candidates = []
            seen = set()
            if query_index == 0:
                print(json.dumps({"query": query_index, "nearest_train_similarity": nearest_similarity}), flush=True)
            if row["input"] in known_by_input:
                add_candidate(candidates, known_by_input[row["input"]], "known_input_lookup", nearest_similarity, seen)
            for rank in order:
                add_candidate(
                    candidates,
                    train_prepared[int(rank)][0]["product"],
                    "nearest_neighbor_template",
                    float(similarities[rank]),
                    seen,
                )
            generated = len(candidates)
            if model is not None:
                products, bad = generate_model_candidates(model, vocab, saved, row["input"], device, args.beam_size)
                invalid_model += bad
                for product in products:
                    add_candidate(candidates, product, "product_transformer_beam", nearest_similarity, seen)
                generated = len(candidates)
            total_generated += generated

            scored = []
            candidate_fps = []
            for candidate in candidates:
                product_value = fingerprint(candidate["product"])
                if product_value is None:
                    continue
                product_fp, product_mol = product_value
                valid = True
                constraint_passed, constraint_details = check_constraints(product_mol, input_fragments)
                max_train_similarity = float(np.max(tanimoto_matrix(product_fp[None, :], train_product)[0]))
                novelty = 1.0 - max_train_similarity
                known_match = max_train_similarity >= 0.999
                candidate_ood_score = product_detector.score_fingerprint(product_fp)
                confidence = candidate_confidence(
                    query_ood_score,
                    input_detector.threshold,
                    constraint_passed,
                )
                scored.append(
                    {
                        "query_index": query_index,
                        "input": row["input"],
                        "candidate_product": candidate["product"],
                        "generator": candidate["generator"],
                        "generation_status": "model_generated"
                        if candidate["generator"] == "product_transformer_beam"
                        else "retrieval_generated",
                        "valid": valid,
                        "constraint_passed": constraint_passed,
                        "constraint_details": constraint_details,
                        "known_reaction_match": known_match,
                        "nearest_neighbor_similarity": candidate["nearest_neighbor_similarity"],
                        "max_train_product_tanimoto": max_train_similarity,
                        "novelty_score": novelty,
                        "input_ood_score": query_ood_score,
                        "input_ood": query_ood_score < input_detector.threshold,
                        "candidate_ood_score": candidate_ood_score,
                        "low_confidence": confidence["low_confidence"],
                        "refusal_reasons": ";".join(confidence["reasons"]),
                        "review_status": "pending",
                        "experiment_status": "not_tested",
                    }
                )
                candidate_fps.append(product_fp)
            scored = [item for item in scored if item["novelty_score"] >= args.min_novelty]
            scored.sort(key=lambda item: (not item["constraint_passed"], -item["novelty_score"]))
            scored = scored[: args.candidate_limit]
            for item in scored:
                review_rows.append(item)
            valid_count = sum(item["constraint_passed"] for item in scored)
            novel_count = sum(not item["known_reaction_match"] for item in scored)
            total_candidates += len(scored)
            total_valid += sum(item["valid"] for item in scored)
            total_constraint += valid_count
            total_novel += novel_count
            diversity = None
            if len(candidate_fps) > 1:
                similarity = tanimoto_matrix(np.stack(candidate_fps), np.stack(candidate_fps))
                upper = similarity[np.triu_indices(len(candidate_fps), k=1)]
                diversity = float(np.mean(1.0 - upper)) if len(upper) else None
                all_valid_similarity.extend(upper.tolist())
            query_metrics.append(
                {
                    "query_index": query_index,
                    "nearest_train_similarity": nearest_similarity,
                    "generated_candidates": generated,
                    "reviewed_candidates": len(scored),
                    "constraint_passed_candidates": valid_count,
                    "novel_candidates": novel_count,
                    "mean_pairwise_diversity": diversity,
                }
            )

    args.output.mkdir(parents=True)
    with (args.output / "review_queue.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for item in review_rows:
            writer.writerow({key: item[key] for key in REVIEW_COLUMNS})
    valid_flags = [bool(item["valid"]) for item in review_rows]
    constraint_flags = [bool(item["constraint_passed"]) for item in review_rows]
    novel_flags = [not bool(item["known_reaction_match"]) for item in review_rows]
    low_confidence_flags = [bool(item["low_confidence"]) for item in review_rows]
    confidence_policy = {
        "ood_alpha": args.ood_alpha,
        "input_ood_threshold": input_detector.threshold,
        "candidate_ood_threshold": product_detector.threshold,
        "low_confidence_rule": "input_ood or constraint_failed",
    }
    by_generator = {}
    for generator in sorted({item["generator"] for item in review_rows}):
        items = [item for item in review_rows if item["generator"] == generator]
        by_generator[generator] = {
            "count": len(items),
            "valid_rate": rate_block([item["valid"] for item in items], args.seed, n_boot=200),
            "constraint_pass_rate": rate_block(
                [item["constraint_passed"] for item in items],
                args.seed,
                n_boot=200,
            ),
            "novel_candidate_rate": rate_block(
                [not item["known_reaction_match"] for item in items],
                args.seed,
                n_boot=200,
            ),
        }
    split_version = dataset_version(manifest, "test")
    predictions = [
        PredictionRecord(
            task="discovery",
            input={"smiles": item["input"], "query_index": item["query_index"]},
            candidates=[
                {
                    "product": item["candidate_product"],
                    "generator": item["generator"],
                    "constraint_passed": bool(item["constraint_passed"]),
                    "novelty_score": float(item["novelty_score"]),
                    "max_train_product_tanimoto": float(item["max_train_product_tanimoto"]),
                    "nearest_neighbor_similarity": float(item["nearest_neighbor_similarity"]),
                }
            ],
            model_version=run_id,
            dataset_version=split_version,
            metadata={
                "generation_status": item["generation_status"],
                "review_status": item["review_status"],
                "experiment_status": item["experiment_status"],
                "known_reaction_match": bool(item["known_reaction_match"]),
                "valid": bool(item["valid"]),
                "input_ood_score": float(item["input_ood_score"]),
                "input_ood": bool(item["input_ood"]),
                "candidate_ood_score": float(item["candidate_ood_score"]),
                "low_confidence": bool(item["low_confidence"]),
                "refusal_reasons": item["refusal_reasons"],
            },
        ).as_dict()
        for item in review_rows
    ]
    report_metrics = {
        "valid_rate": rate_block(valid_flags, args.seed),
        "constraint_pass_rate": rate_block(constraint_flags, args.seed),
        "novel_candidate_rate": rate_block(novel_flags, args.seed),
        "low_confidence_rate": rate_block(low_confidence_flags, args.seed),
        "by_generator": by_generator,
        "queries_evaluated": len(query_metrics),
        "generated_candidates": total_generated,
        "reviewed_candidates": total_candidates,
        "model_invalid_generated_candidates": invalid_model,
    }
    report = create_report(
        "discovery-ord-full:discovery-baseline:test",
        "discovery",
        run_id,
        split_version,
        "test",
        report_metrics,
        predictions=predictions,
        metadata={
            "experiment": str(args.output),
            "seed": args.seed,
            "query_count": len(query_metrics),
            "confidence_policy": confidence_policy,
            "status_schema": {
                "generation_status": "model_generated | retrieval_generated",
                "review_status": "pending (set by chemistry reviewer)",
                "experiment_status": "not_tested (only experimental validation can change this)",
            },
            "note": "Candidates are computational screening results; none are experimentally validated.",
        },
    )
    report_path = save_report(args.output, report, filename="report_test.json")
    result = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "dataset": {
            "path": str(args.data),
            "manifest_sha256": sha256(args.data / "manifest.json"),
            "revision": manifest["revision"],
        },
        "loaded": manifest["loaded_examples"],
        "queries_evaluated": len(query_metrics),
        "generated_candidates": total_generated,
        "model_invalid_generated_candidates": invalid_model,
        "reviewed_candidates": total_candidates,
        "valid_rate": total_valid / total_candidates if total_candidates else 0.0,
        "constraint_pass_rate": total_constraint / total_candidates if total_candidates else 0.0,
        "novel_candidate_rate": total_novel / total_candidates if total_candidates else 0.0,
        "mean_nearest_train_similarity": float(np.mean(nearest_similarities)) if nearest_similarities else None,
        "mean_pairwise_product_diversity": float(np.mean(all_valid_similarity)) if all_valid_similarity else None,
        "status_schema": {
            "generation_status": "model_generated | retrieval_generated",
            "review_status": "pending (set by chemistry reviewer)",
            "experiment_status": "not_tested (only experimental validation can change this)",
        },
        "low_confidence_candidates": sum(low_confidence_flags),
        "low_confidence_rate": report_metrics["low_confidence_rate"]["point"]["rate"],
        "confidence_policy": confidence_policy,
        "confidence_intervals": {
            "valid_rate": report_metrics["valid_rate"],
            "constraint_pass_rate": report_metrics["constraint_pass_rate"],
            "novel_candidate_rate": report_metrics["novel_candidate_rate"],
            "low_confidence_rate": report_metrics["low_confidence_rate"],
        },
        "by_generator": by_generator,
        "reports": {"test": str(report_path)},
        "queries": query_metrics,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "run_id",
                    "queries_evaluated",
                    "generated_candidates",
                    "reviewed_candidates",
                    "valid_rate",
                    "constraint_pass_rate",
                    "novel_candidate_rate",
                    "mean_nearest_train_similarity",
                    "mean_pairwise_product_diversity",
                )
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate and screen reaction discovery candidates")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--output", type=Path, default=Path("experiments/discovery-baseline-local"))
    parser.add_argument("--max-train", type=positive, default=3000)
    parser.add_argument("--max-query", type=positive, default=20)
    parser.add_argument("--neighbors", type=positive, default=5)
    parser.add_argument("--candidate-limit", type=positive, default=10)
    parser.add_argument("--min-novelty", type=float, default=0.0)
    parser.add_argument("--beam-size", type=positive, default=3)
    parser.add_argument("--ood-alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not 0 <= args.min_novelty <= 1:
        parser.error("--min-novelty must be in [0, 1]")
    if not 0 < args.ood_alpha < 1:
        parser.error("--ood-alpha must be in (0, 1)")
    run(args)


if __name__ == "__main__":
    main()
