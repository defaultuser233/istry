import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import uuid

import joblib
import numpy as np
from ord_schema import datasets
from ord_schema.message_helpers import smiles_from_compound
from ord_schema.proto.reaction_pb2 import ReactionRole
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputClassifier

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, split_for
from chem_ai.datasets.ord_corpus import parse_reaction
from chem_ai.evaluation.calibration import expected_calibration_error, platt_calibrate
from chem_ai.evaluation.constraints import check_condition_prediction, summarize_constraint_checks
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    rate_metrics,
    regression_metrics,
    save_report,
)
from chem_ai.ingestion.ord import load_or_create_manifest, verify

FEATURE_SIZE = 1024
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FEATURE_SIZE)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def component_label(component):
    smiles = smiles_from_compound(component)
    if smiles:
        normalized = canonical(smiles)
        if normalized:
            return normalized
    for identifier in component.identifiers:
        if identifier.value.strip():
            return identifier.value.strip()
    return None


def substrate_smiles(reaction):
    substrates = set()
    for reaction_input in reaction.inputs.values():
        for component in reaction_input.components:
            if component.reaction_role == ReactionRole.REACTANT:
                label = component_label(component)
                if label:
                    substrates.add(label)
    if not substrates:
        from ord_schema.proto.reaction_pb2 import ReactionIdentifier

        for identifier in reaction.identifiers:
            if identifier.type in (ReactionIdentifier.REACTION_SMILES, ReactionIdentifier.REACTION_CXSMILES):
                reactants = identifier.value.split(">", 1)[0]
                for fragment in reactants.split("."):
                    normalized = canonical(fragment)
                    if normalized:
                        substrates.add(normalized)
                break
    if not substrates:
        return None
    return canonical(".".join(sorted(substrates)))


def condition_labels(reaction):
    solvents = set()
    catalysts = set()
    for reaction_input in reaction.inputs.values():
        for component in reaction_input.components:
            label = component_label(component)
            if label is None:
                continue
            role = component.reaction_role
            if role == ReactionRole.SOLVENT:
                solvents.add(label)
            elif role in (ReactionRole.REAGENT, ReactionRole.CATALYST):
                catalysts.add(label)
    temperature = None
    if reaction.conditions.HasField("temperature") and reaction.conditions.temperature.HasField("setpoint"):
        setpoint = reaction.conditions.temperature.setpoint
        if setpoint.HasField("value"):
            value = float(setpoint.value)
            unit = setpoint.TemperatureUnit.Name(setpoint.units)
            if unit == "FAHRENHEIT":
                value = (value - 32) * 5 / 9
            elif unit == "KELVIN":
                value -= 273.15
            if math.isfinite(value):
                temperature = value
    reaction_time_hours = None
    for outcome in reaction.outcomes:
        if outcome.HasField("reaction_time") and outcome.reaction_time.HasField("value"):
            value = float(outcome.reaction_time.value)
            unit = outcome.reaction_time.TimeUnit.Name(outcome.reaction_time.units)
            scale = {"DAY": 24.0, "HOUR": 1.0, "MINUTE": 1 / 60, "SECOND": 1 / 3600}.get(unit)
            if scale is not None and math.isfinite(value * scale):
                reaction_time_hours = value * scale
            break
    return sorted(solvents), sorted(catalysts), temperature, reaction_time_hours


def fingerprint_pair(reactant_product):
    parts = []
    for smiles in reactant_product.split("|"):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        parts.append(np.asarray(FINGERPRINT.GetFingerprintAsNumPy(molecule), dtype=np.float32))
    return np.concatenate(parts)


def load_dataset_examples(parquet_path, entry, dataset_id, dataset_name, seed, limit):
    view = datasets.load_dataset(parquet_path)
    candidates = []
    rng = random.Random(seed)
    total = 0
    with rdBase.BlockLogs():
        for reaction in view.reactions:
            group_id = (
                f"patent:{reaction.provenance.patent.strip().upper()}"
                if reaction.provenance.patent.strip()
                else f"doi:{reaction.provenance.doi.strip().lower()}"
                if reaction.provenance.doi.strip()
                else f"url:{reaction.provenance.publication_url.strip()}"
                if reaction.provenance.publication_url.strip()
                else f"record:{dataset_id}:{reaction.reaction_id}"
            )
            solvents, catalysts, temperature, reaction_time = condition_labels(reaction)
            if not solvents and not catalysts and temperature is None and reaction_time is None:
                continue
            reason, row = parse_reaction(reaction, dataset_id, dataset_name, entry["path"], 256, 128)
            if reason:
                continue
            substrate = substrate_smiles(reaction)
            if substrate is None:
                continue
            total += 1
            item = {
                "split": split_for(f"pair:{substrate}|{row['product']}", seed),
                "substrates": substrate,
                "product": row["product"],
                "input": f"{substrate}.{row['product']}",
                "reaction_id": (
                    row["source_records"][0].get("reaction_id") or row["source_records"][0].get("record_id")
                    if row.get("source_records")
                    else None
                ),
                "solvents": solvents,
                "catalysts": catalysts,
                "temperature": temperature,
                "time_hours": reaction_time,
                "group_id": group_id,
            }
            if len(candidates) < limit:
                candidates.append(item)
            else:
                index = rng.randrange(total)
                if index < limit:
                    candidates[index] = item
    reservoirs = {split: [] for split in SPLITS}
    solvent_counts = Counter()
    catalyst_counts = Counter()
    with rdBase.BlockLogs():
        for item in candidates:
            features = fingerprint_pair(f"{item.pop('substrates')}|{item.pop('product')}")
            if features is None:
                continue
            item["features"] = features
            reservoirs[item["split"]].append(item)
            solvent_counts.update(item["solvents"])
            catalyst_counts.update(item["catalysts"])
    return reservoirs, total, solvent_counts, catalyst_counts


def rank_hit(probabilities, labels, truth, k):
    if not truth:
        return None
    ranked = sorted(range(len(labels)), key=lambda index: probabilities[index], reverse=True)
    return bool(set(truth) & {labels[index] for index in ranked[:k]})


def top_k_hit_flags(probabilities, labels, truths, k):
    return [rank_hit(probabilities[index], labels, truths[index], k) for index in range(len(truths)) if truths[index]]


def top_labels(probabilities, labels, k):
    ranked = sorted(range(len(labels)), key=lambda index: probabilities[index], reverse=True)
    return [{"label": labels[index], "probability": float(probabilities[index])} for index in ranked[:k]]


def multilabel_metrics(probabilities, labels, truths, k):
    y_true = np.zeros((len(truths), len(labels)), dtype=np.int8)
    label_index = {label: index for index, label in enumerate(labels)}
    for row_index, truth in enumerate(truths):
        for label in truth:
            if label in label_index:
                y_true[row_index, label_index[label]] = 1
    y_pred = (probabilities >= 0.5).astype(np.int8)
    hits = [rank_hit(probabilities[index], labels, truths[index], k) for index in range(len(truths)) if truths[index]]
    return {
        "rows_with_truth": sum(bool(truth) for truth in truths),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"top{k}_hit": float(np.mean(hits)) if hits else None,
    }


def train_and_evaluate(args):
    manifest = load_or_create_manifest(args.source_manifest)
    entry = next(item for item in manifest["files"] if item["path"] == args.parquet_path)
    path = args.raw_dir / Path(entry["path"]).relative_to("data")
    if not verify(path, entry):
        raise ValueError(f"Raw ORD file verification failed: {path}")
    splits, total, solvent_counts, catalyst_counts = load_dataset_examples(
        path, entry, args.dataset_id, args.dataset_name, args.seed, args.max_examples
    )
    if not all(splits[split] for split in SPLITS):
        raise ValueError(f"Empty split: {[len(splits[split]) for split in SPLITS]}")
    train = splits["train"]
    solvent_labels = [
        label for label, count in solvent_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    catalyst_labels = [
        label for label, count in catalyst_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    if not solvent_labels and not catalyst_labels:
        raise ValueError("No repeated condition labels")
    start = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    feature_sets = {split: np.stack([item["features"] for item in rows]) for split, rows in splits.items()}

    def indicator(rows, labels):
        if not labels:
            return np.zeros((len(rows), 0), dtype=np.int8)
        index = {label: position for position, label in enumerate(labels)}
        y = np.zeros((len(rows), len(labels)), dtype=np.int8)
        for row_index, row in enumerate(rows):
            key = "solvents" if labels is solvent_labels else "catalysts"
            for label in row[key]:
                if label in index:
                    y[row_index, index[label]] = 1
        return y

    solvent_model = None
    solvent_metrics = {}
    solvent_probs = {}
    solvent_hits = {}
    if solvent_labels:
        solvent_model = MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=args.trees,
                random_state=args.seed,
                n_jobs=args.workers,
                min_samples_leaf=2,
                max_features="sqrt",
            )
        ).fit(feature_sets["train"], indicator(train, solvent_labels))
        for split in ("validation", "test"):
            probabilities = solvent_model.predict_proba(feature_sets[split])
            probabilities = np.column_stack([p[:, 1] if p.shape[1] > 1 else np.zeros(len(p)) for p in probabilities])
            solvent_probs[split] = probabilities
            truths = [row["solvents"] for row in splits[split]]
            solvent_metrics[split] = multilabel_metrics(probabilities, solvent_labels, truths, args.top_k)
            solvent_hits[split] = top_k_hit_flags(probabilities, solvent_labels, truths, args.top_k)

    catalyst_model = None
    catalyst_metrics = {}
    catalyst_probs = {}
    catalyst_hits = {}
    if catalyst_labels:
        catalyst_model = MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=args.trees,
                random_state=args.seed,
                n_jobs=args.workers,
                min_samples_leaf=2,
                max_features="sqrt",
            )
        ).fit(feature_sets["train"], indicator(train, catalyst_labels))
        for split in ("validation", "test"):
            probabilities = catalyst_model.predict_proba(feature_sets[split])
            probabilities = np.column_stack([p[:, 1] if p.shape[1] > 1 else np.zeros(len(p)) for p in probabilities])
            catalyst_probs[split] = probabilities
            truths = [row["catalysts"] for row in splits[split]]
            catalyst_metrics[split] = multilabel_metrics(probabilities, catalyst_labels, truths, args.top_k)
            catalyst_hits[split] = top_k_hit_flags(probabilities, catalyst_labels, truths, args.top_k)

    numeric_models = {}
    numeric_metrics = {}
    numeric_predictions = {}
    for key in ("temperature", "time_hours"):
        train_rows = [row for row in train if row[key] is not None]
        if len(train_rows) < 10:
            continue
        x_train = np.stack([row["features"] for row in train_rows])
        y_train = np.asarray([row[key] for row in train_rows], dtype=np.float32)
        model = RandomForestRegressor(
            n_estimators=args.trees,
            random_state=args.seed,
            n_jobs=args.workers,
            min_samples_leaf=2,
            max_features="sqrt",
        )
        model.fit(x_train, y_train)
        numeric_models[key] = model
        numeric_metrics[key] = {}
        numeric_predictions[key] = {}
        for split in ("validation", "test"):
            split_rows = splits[split]
            indices = [index for index, row in enumerate(split_rows) if row[key] is not None]
            if not indices:
                continue
            x = np.stack([split_rows[index]["features"] for index in indices])
            y = np.asarray([split_rows[index][key] for index in indices], dtype=np.float32)
            prediction = model.predict(x)
            numeric_predictions[key][split] = {
                "indices": indices,
                "truth": y,
                "prediction": prediction,
            }
            numeric_metrics[key][split] = {
                "count": len(indices),
                "mae": float(mean_absolute_error(y, prediction)),
                "rmse": float(math.sqrt(np.mean((y - prediction) ** 2))),
                "r2": float(r2_score(y, prediction)) if len(indices) > 1 else None,
                "ci": bootstrap_ci(regression_metrics, y, prediction, n_boot=200, seed=args.seed),
            }

    calibration_results = {"solvent": {}, "catalyst_or_reagent": {}}
    for task_name, labels, model, probabilities_by_split, metrics_by_split in (
        ("solvent", solvent_labels, solvent_model, solvent_probs, solvent_metrics),
        ("catalyst_or_reagent", catalyst_labels, catalyst_model, catalyst_probs, catalyst_metrics),
    ):
        if model is None or not labels:
            continue
        validation_truth = indicator(splits["validation"], labels)
        test_truth = indicator(splits["test"], labels)
        validation_probabilities = probabilities_by_split["validation"]
        test_probabilities = probabilities_by_split["test"]
        calibration_results[task_name] = {}
        for split, truth, raw_probabilities in (
            ("validation", validation_truth, validation_probabilities),
            ("test", test_truth, test_probabilities),
        ):
            calibrated = platt_calibrate(validation_probabilities, validation_truth, raw_probabilities)
            before = expected_calibration_error(raw_probabilities.ravel(), truth.ravel())
            after = expected_calibration_error(calibrated.ravel(), truth.ravel())
            calibrated_metrics = multilabel_metrics(
                calibrated,
                labels,
                [row["solvents" if task_name == "solvent" else "catalysts"] for row in splits[split]],
                args.top_k,
            )
            calibration_results[task_name][split] = {
                "ece_before": before,
                "ece_after_platt": after,
                "calibrated_multilabel_metrics": calibrated_metrics,
            }
            metrics_by_split[split]["probability_ece_before"] = before["ece"]
            metrics_by_split[split]["probability_ece_after_platt"] = after["ece"]
            metrics_by_split[split]["calibrated_multilabel_metrics"] = calibrated_metrics

    args.output.mkdir(parents=True, exist_ok=False)
    if solvent_model is not None:
        joblib.dump(solvent_model, args.output / "solvent_model.joblib")
    if catalyst_model is not None:
        joblib.dump(catalyst_model, args.output / "catalyst_model.joblib")
    for key, model in numeric_models.items():
        joblib.dump(model, args.output / f"{key}_model.joblib")
    dataset_version_value = f"{args.dataset_id}@{manifest['revision']}"
    input_boundary = (
        "reactant-role substrates plus target product; reagents, catalysts and solvents excluded from features"
    )
    reports = {}
    constraint_checks_by_split = {}
    for split in ("validation", "test"):
        rows = splits[split]
        report_metrics = {
            "solvent": dict(solvent_metrics.get(split, {})),
            "catalyst_or_reagent": dict(catalyst_metrics.get(split, {})),
            "numeric": numeric_metrics,
            "calibration": {key: values.get(split, {}) for key, values in calibration_results.items()},
            "top_k": args.top_k,
        }
        if solvent_hits.get(split):
            report_metrics["solvent"]["top_k_hit_ci"] = bootstrap_ci(
                rate_metrics,
                np.asarray(solvent_hits[split], dtype=bool),
                n_boot=500,
                seed=args.seed,
            )
        if catalyst_hits.get(split):
            report_metrics["catalyst_or_reagent"]["top_k_hit_ci"] = bootstrap_ci(
                rate_metrics,
                np.asarray(catalyst_hits[split], dtype=bool),
                n_boot=500,
                seed=args.seed,
            )
        numeric_by_index = {}
        for key in ("temperature", "time_hours"):
            info = numeric_predictions.get(key, {}).get(split)
            if info:
                for position, row_index in enumerate(info["indices"]):
                    numeric_by_index.setdefault(row_index, {})[key] = float(info["prediction"][position])
        constraint_results = []
        for index, row in enumerate(rows):
            numeric_entry = numeric_by_index.get(index, {})
            constraint_results.append(
                check_condition_prediction(
                    solvents=(
                        [
                            item["label"]
                            for item in top_labels(
                                solvent_probs[split][index],
                                solvent_labels,
                                args.top_k,
                            )
                        ]
                        if solvent_model is not None
                        else None
                    ),
                    catalysts=(
                        [
                            item["label"]
                            for item in top_labels(
                                catalyst_probs[split][index],
                                catalyst_labels,
                                args.top_k,
                            )
                        ]
                        if catalyst_model is not None
                        else None
                    ),
                    temperature=numeric_entry.get("temperature"),
                    time_hours=numeric_entry.get("time_hours"),
                    allowed_labels={"solvents": solvent_labels, "catalysts_or_reagents": catalyst_labels},
                )
            )
        report_metrics["constraint_checks"] = summarize_constraint_checks(constraint_results)
        constraint_checks_by_split[split] = report_metrics["constraint_checks"]
        records = []
        for index, row in enumerate(rows):
            candidates = []
            if solvent_model is not None:
                candidates.extend(
                    {"type": "solvent", **item}
                    for item in top_labels(solvent_probs[split][index], solvent_labels, args.top_k)
                )
            if catalyst_model is not None:
                candidates.extend(
                    {"type": "catalyst_or_reagent", **item}
                    for item in top_labels(catalyst_probs[split][index], catalyst_labels, args.top_k)
                )
            candidates.append({"type": "numeric", **numeric_by_index.get(index, {})})
            records.append(
                PredictionRecord(
                    task="condition",
                    input={"smiles": row.get("input"), "reaction_id": row.get("reaction_id")},
                    candidates=candidates,
                    model_version=run_id,
                    dataset_version=dataset_version_value,
                    metadata={
                        "truth": {
                            "solvents": row["solvents"],
                            "catalysts_or_reagents": row["catalysts"],
                            "temperature": row["temperature"],
                            "time_hours": row["time_hours"],
                        },
                        "group_id": row["group_id"],
                    },
                ).as_dict()
            )
        report = create_report(
            f"condition-pfizer-hte:condition-baseline:{split}",
            "condition",
            run_id,
            dataset_version_value,
            split,
            report_metrics,
            predictions=records,
            metadata={
                "experiment": str(args.output),
                "input_boundary": input_boundary,
                "seed": args.seed,
                "label_vocab": {"solvents": solvent_labels, "catalysts_or_reagents": catalyst_labels},
                "dataset": {
                    "path": entry["path"],
                    "dataset_id": args.dataset_id,
                    "source_revision": manifest["revision"],
                },
            },
        )
        reports[split] = str(save_report(args.output, report, filename=f"report_{split}.json"))
    result = {
        "run_id": run_id,
        "started_at_utc": start.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "dataset": {
            "path": entry["path"],
            "dataset_id": args.dataset_id,
            "dataset_name": args.dataset_name,
            "source_revision": manifest["revision"],
            "total_condition_examples": total,
        },
        "loaded": {split: len(splits[split]) for split in SPLITS},
        "label_vocab": {"solvents": solvent_labels, "catalysts_or_reagents": catalyst_labels},
        "features": {"morgan_bits_each": FEATURE_SIZE, "inputs": ["substrates_only", "product"]},
        "input_boundary": input_boundary,
        "metrics": {
            "solvent": solvent_metrics,
            "catalyst_or_reagent": catalyst_metrics,
            "numeric": numeric_metrics,
        },
        "calibration": calibration_results,
        "constraint_checks": constraint_checks_by_split,
        "reports": reports,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train an ORD condition recommendation baseline")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--parquet-path", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-examples", type=positive, default=20000)
    parser.add_argument("--trees", type=positive, default=80)
    parser.add_argument("--top-labels", type=positive, default=20)
    parser.add_argument("--min-label-count", type=positive, default=20)
    parser.add_argument("--top-k", type=positive, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workers == 0:
        parser.error("--workers cannot be zero")
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
