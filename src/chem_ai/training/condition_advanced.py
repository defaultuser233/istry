import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from chem_ai.datasets.ord import SPLITS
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
from chem_ai.training.condition_baseline import (
    load_dataset_examples,
    multilabel_metrics,
    top_k_hit_flags,
    top_labels,
)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def indicator(rows, labels, solvent_labels):
    if not labels:
        return np.zeros((len(rows), 0), dtype=np.int8)
    index = {label: position for position, label in enumerate(labels)}
    key = "solvents" if labels is solvent_labels else "catalysts"
    matrix = np.zeros((len(rows), len(labels)), dtype=np.int8)
    for row_index, row in enumerate(rows):
        for label in row[key]:
            if label in index:
                matrix[row_index, index[label]] = 1
    return matrix


def fit_multilabel(train_x, train_y, validation_x, test_x, args):
    probabilities = {"validation": [], "test": []}
    models = []
    for column in range(train_y.shape[1]):
        y_train = train_y[:, column]
        if y_train.sum() == 0 or y_train.sum() == len(y_train):
            constant = float(y_train.mean())
            probabilities["validation"].append(np.full(len(validation_x), constant))
            probabilities["test"].append(np.full(len(test_x), constant))
            models.append(None)
            continue
        model = HistGradientBoostingClassifier(
            max_iter=args.iterations,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            l2_regularization=1.0,
            max_features=args.max_features,
            early_stopping=False,
            random_state=args.seed,
        ).fit(train_x, y_train)
        models.append(model)
        for split, features in (("validation", validation_x), ("test", test_x)):
            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(features)[:, list(model.classes_).index(1)]
            else:
                probability = model.decision_function(features)
            probabilities[split].append(probability)
    return models, {split: np.column_stack(values) for split, values in probabilities.items()}


def run(args):
    manifest = load_or_create_manifest(args.source_manifest)
    entry = next(item for item in manifest["files"] if item["path"] == args.parquet_path)
    path = args.raw_dir / Path(entry["path"]).relative_to("data")
    if not verify(path, entry):
        raise ValueError(f"Raw ORD file verification failed: {path}")
    splits, total, solvent_counts, catalyst_counts = load_dataset_examples(
        path,
        entry,
        args.dataset_id,
        args.dataset_name,
        args.seed,
        args.max_examples,
    )
    if not all(splits[split] for split in SPLITS):
        raise ValueError("Empty split")
    train = splits["train"]
    solvent_labels = [
        label for label, count in solvent_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    catalyst_labels = [
        label for label, count in catalyst_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    feature_sets = {split: np.stack([item["features"] for item in rows]) for split, rows in splits.items()}
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    args.output.mkdir(parents=True, exist_ok=False)

    model_version = run_id
    dataset_version_value = f"{args.dataset_id}@{manifest['revision']}"
    input_boundary = (
        "reactant-role substrates plus target product; reagents, catalysts and solvents excluded from features"
    )
    result = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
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
        "model": {
            "type": "HistGradientBoosting",
            "iterations": args.iterations,
            "learning_rate": args.learning_rate,
            "max_leaf_nodes": args.max_leaf_nodes,
            "max_features": args.max_features,
        },
        "metrics": {"solvent": {}, "catalyst_or_reagent": {}, "numeric": {}},
        "calibration": {"solvent": {}, "catalyst_or_reagent": {}},
        "constraint_checks": {},
        "reports": {},
    }
    probabilities = {}
    calibrated_by_split = {}
    saved_models = {}
    for task_name, labels in (("solvent", solvent_labels), ("catalyst_or_reagent", catalyst_labels)):
        if not labels:
            continue
        train_y = indicator(train, labels, solvent_labels)
        models, task_probabilities = fit_multilabel(
            feature_sets["train"],
            train_y,
            feature_sets["validation"],
            feature_sets["test"],
            args,
        )
        saved_models[task_name] = models
        probabilities[task_name] = task_probabilities
        validation_y = indicator(splits["validation"], labels, solvent_labels)
        test_y = indicator(splits["test"], labels, solvent_labels)
        for split, truth in (("validation", validation_y), ("test", test_y)):
            truths = [row["solvents" if task_name == "solvent" else "catalysts"] for row in splits[split]]
            raw_probabilities = task_probabilities[split]
            calibrated = platt_calibrate(task_probabilities["validation"], validation_y, raw_probabilities)
            calibrated_by_split[(task_name, split)] = calibrated
            before = expected_calibration_error(raw_probabilities.ravel(), truth.ravel())
            after = expected_calibration_error(calibrated.ravel(), truth.ravel())
            metrics_entry = multilabel_metrics(raw_probabilities, labels, truths, args.top_k)
            metrics_entry["top_k_hit_ci"] = bootstrap_ci(
                rate_metrics,
                np.asarray(top_k_hit_flags(raw_probabilities, labels, truths, args.top_k), dtype=bool),
                n_boot=500,
                seed=args.seed,
            )
            metrics_entry["probability_ece_before"] = before["ece"]
            metrics_entry["probability_ece_after_platt"] = after["ece"]
            metrics_entry["calibrated_multilabel_metrics"] = multilabel_metrics(
                calibrated,
                labels,
                truths,
                args.top_k,
            )
            result["metrics"][task_name][split] = metrics_entry
            result["calibration"][task_name][split] = {
                "ece_before": before,
                "ece_after_platt": after,
            }

    numeric_predictions = {}
    for key in ("temperature", "time_hours"):
        train_rows = [row for row in train if row[key] is not None]
        if len(train_rows) < 10:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=args.iterations,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            l2_regularization=1.0,
            max_features=args.max_features,
            early_stopping=False,
            random_state=args.seed,
        ).fit(
            np.stack([row["features"] for row in train_rows]),
            np.asarray([row[key] for row in train_rows], dtype=np.float32),
        )
        saved_models[key] = model
        result["metrics"]["numeric"][key] = {}
        numeric_predictions[key] = {}
        for split in ("validation", "test"):
            rows = splits[split]
            indices = [index for index, row in enumerate(rows) if row[key] is not None]
            if not indices:
                continue
            x = np.stack([rows[index]["features"] for index in indices])
            y = np.asarray([rows[index][key] for index in indices], dtype=np.float32)
            prediction = model.predict(x)
            numeric_predictions[key][split] = {
                "indices": indices,
                "truth": y,
                "prediction": prediction,
            }
            result["metrics"]["numeric"][key][split] = {
                "count": len(indices),
                "mae": float(mean_absolute_error(y, prediction)),
                "rmse": float(math.sqrt(np.mean((y - prediction) ** 2))),
                "r2": float(r2_score(y, prediction)) if len(indices) > 1 else None,
                "ci": bootstrap_ci(regression_metrics, y, prediction, n_boot=200, seed=args.seed),
            }

    for split in ("validation", "test"):
        rows = splits[split]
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
                                probabilities["solvent"][split][index],
                                solvent_labels,
                                args.top_k,
                            )
                        ]
                        if "solvent" in probabilities
                        else None
                    ),
                    catalysts=(
                        [
                            item["label"]
                            for item in top_labels(
                                probabilities["catalyst_or_reagent"][split][index],
                                catalyst_labels,
                                args.top_k,
                            )
                        ]
                        if "catalyst_or_reagent" in probabilities
                        else None
                    ),
                    temperature=numeric_entry.get("temperature"),
                    time_hours=numeric_entry.get("time_hours"),
                    allowed_labels={"solvents": solvent_labels, "catalysts_or_reagents": catalyst_labels},
                )
            )
        constraint_summary = summarize_constraint_checks(constraint_results)
        result["constraint_checks"][split] = constraint_summary
        records = []
        for index, row in enumerate(rows):
            candidates = []
            if "solvent" in probabilities:
                candidates.extend(
                    {"type": "solvent", **item}
                    for item in top_labels(probabilities["solvent"][split][index], solvent_labels, args.top_k)
                )
            if "catalyst_or_reagent" in probabilities:
                candidates.extend(
                    {"type": "catalyst_or_reagent", **item}
                    for item in top_labels(
                        probabilities["catalyst_or_reagent"][split][index],
                        catalyst_labels,
                        args.top_k,
                    )
                )
            candidates.append({"type": "numeric", **numeric_by_index.get(index, {})})
            records.append(
                PredictionRecord(
                    task="condition",
                    input={"smiles": row.get("input"), "reaction_id": row.get("reaction_id")},
                    candidates=candidates,
                    model_version=model_version,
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
            f"condition-pfizer-hte:condition-hgb-advanced:{split}",
            "condition",
            model_version,
            dataset_version_value,
            split,
            {
                "solvent": result["metrics"]["solvent"].get(split, {}),
                "catalyst_or_reagent": result["metrics"]["catalyst_or_reagent"].get(split, {}),
                "numeric": result["metrics"]["numeric"],
                "calibration": {key: values.get(split, {}) for key, values in result["calibration"].items()},
                "constraint_checks": constraint_summary,
                "top_k": args.top_k,
            },
            predictions=records,
            metadata={
                "experiment": str(args.output),
                "input_boundary": input_boundary,
                "model": result["model"],
                "seed": args.seed,
            },
        )
        result["reports"][split] = str(save_report(args.output, report, filename=f"report_{split}.json"))

    joblib.dump(saved_models, args.output / "models.joblib")
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": run_id,
                "solvent_test": result["metrics"]["solvent"].get("test"),
                "catalyst_test": result["metrics"]["catalyst_or_reagent"].get("test"),
                "numeric_test": {key: values.get("test") for key, values in result["metrics"]["numeric"].items()},
            },
            indent=2,
            default=str,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train a HistGradientBoosting condition baseline on Pfizer HTE data")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--parquet-path", default="data/d9/ord_dataset-d92976309c3a48a3a64a4cf5e7048086.parquet")
    parser.add_argument("--dataset-id", default="ord_dataset-d92976309c3a48a3a64a4cf5e7048086")
    parser.add_argument("--dataset-name", default="39k HTE dataset from Pfizer")
    parser.add_argument("--output", type=Path, default=Path("experiments/condition-pfizer-hte-local-hgb"))
    parser.add_argument("--max-examples", type=positive, default=20000)
    parser.add_argument("--iterations", type=positive, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--max-leaf-nodes", type=positive, default=15)
    parser.add_argument("--max-features", type=float, default=0.5)
    parser.add_argument("--top-labels", type=positive, default=10)
    parser.add_argument("--min-label-count", type=positive, default=20)
    parser.add_argument("--top-k", type=positive, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
