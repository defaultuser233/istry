import argparse
import csv
import json
from pathlib import Path
import random

import joblib
import numpy as np

from chem_ai.datasets.ord import SPLITS, sha256
from chem_ai.evaluation.calibration import apply_interval_scale, calibrate_interval_scale
from chem_ai.evaluation.constraints import check_yield_prediction, summarize_constraint_checks
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    dataset_version,
    interval_metrics,
    regression_metrics,
    save_report,
)
from chem_ai.training.yield_baseline import condition_features, fingerprint


def load_examples(directory, split, limit, seed):
    path = directory / f"{split}.jsonl"
    rng = random.Random(seed + SPLITS.index(split))
    reservoir = []
    total = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            base = fingerprint(f"{row['input']}.{row['product']}")
            if base is None:
                continue
            for source in row.get("source_records", []):
                dataset_name = (source.get("source") or {}).get("dataset_name") or "unknown"
                outcome = source.get("outcome") or {}
                for measurement in outcome.get("yields", []):
                    value = measurement.get("value")
                    if value is None or not 0 <= float(value) <= 100:
                        continue
                    features = np.concatenate((base, condition_features(source)))
                    context = {
                        "input": row["input"],
                        "product": row["product"],
                        "reaction_id": source.get("reaction_id"),
                        "dataset_id": source.get("dataset_id"),
                        "group_id": row.get("group_id"),
                    }
                    item = (
                        features,
                        float(value),
                        measurement.get("details") or "unknown",
                        dataset_name,
                        context,
                    )
                    total += 1
                    if len(reservoir) < limit:
                        reservoir.append(item)
                    else:
                        index = rng.randrange(total)
                        if index < limit:
                            reservoir[index] = item
    if not reservoir:
        raise ValueError(f"No yield examples in {path}")
    x = np.stack([item[0] for item in reservoir])
    y = np.asarray([item[1] for item in reservoir], dtype=np.float32)
    types = [item[2] for item in reservoir]
    datasets = [item[3] for item in reservoir]
    contexts = [item[4] for item in reservoir]
    return x, y, types, datasets, contexts


def grouped_metrics(y, prediction, groups, minimum=20):
    result = {}
    for group in sorted(set(groups)):
        mask = np.asarray([value == group for value in groups])
        if int(mask.sum()) < minimum:
            continue
        result[group] = regression_metrics(y[mask], prediction[mask])
    return result


def grouped_bootstrap(y, prediction, groups, minimum=20, n_boot=100, seed=42):
    result = {}
    for group in sorted(set(groups)):
        mask = np.asarray([value == group for value in groups])
        if int(mask.sum()) < minimum:
            continue
        result[group] = bootstrap_ci(
            regression_metrics,
            y[mask],
            prediction[mask],
            n_boot=n_boot,
            seed=seed,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate yield model intervals, grouped errors, and raw predictions")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--experiment", type=Path, default=Path("experiments/yield-ord-full-local"))
    parser.add_argument("--output", type=Path, default=Path("experiments/yield-ord-full-local/analysis.json"))
    parser.add_argument("--predictions", type=Path, default=Path("experiments/yield-ord-full-local/predictions.csv"))
    parser.add_argument("--max-examples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        if sha256(args.data / f"{split}.jsonl") != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Split hash mismatch: {split}")
    model = joblib.load(args.experiment / "model.joblib")
    metrics_path = args.experiment / "metrics.json"
    model_version = "yield-rf-unknown"
    if metrics_path.exists():
        model_version = json.loads(metrics_path.read_text(encoding="utf-8")).get("run_id", model_version)
    result = {
        "dataset_revision": manifest["revision"],
        "model_path": str(args.experiment / "model.joblib"),
        "model_version": model_version,
        "seed": args.seed,
        "max_examples": args.max_examples,
        "splits": {},
    }
    validation_scale = None
    for split in SPLITS:
        if split == "train":
            continue
        x, y, types, datasets, contexts = load_examples(args.data, split, args.max_examples, args.seed)
        prediction = np.clip(model.predict(x), 0, 100)
        tree_predictions = np.stack([tree.predict(x) for tree in model.estimators_], axis=0)
        lower = np.percentile(tree_predictions, 10, axis=0)
        upper = np.percentile(tree_predictions, 90, axis=0)
        overall_ci = bootstrap_ci(regression_metrics, y, prediction, n_boot=200, seed=args.seed)
        intervals_ci = bootstrap_ci(interval_metrics, y, lower, upper, n_boot=200, seed=args.seed)
        if split == "validation":
            calibration = calibrate_interval_scale(y, prediction, lower, upper, target_coverage=0.8)
            calibration["scale_used_from"] = "validation_in_sample"
            validation_scale = calibration["scale"]
        else:
            calibration = {
                "scale": validation_scale if validation_scale is not None else 1.0,
                "target_coverage": 0.8,
                "scale_used_from": "validation",
            }
        calibrated_lower, calibrated_upper = apply_interval_scale(
            prediction,
            lower,
            upper,
            calibration["scale"],
            minimum=0.0,
            maximum=100.0,
        )
        calibration["calibrated_intervals_10_90"] = interval_metrics(
            y,
            calibrated_lower,
            calibrated_upper,
        )
        constraint_results = [
            check_yield_prediction(float(prediction[index]), float(lower[index]), float(upper[index]))
            for index in range(len(y))
        ]
        split_result = {
            "overall": regression_metrics(y, prediction),
            "overall_ci": overall_ci,
            "intervals_10_90": interval_metrics(y, lower, upper),
            "intervals_10_90_ci": intervals_ci,
            "interval_calibration_80": calibration,
            "constraint_checks": summarize_constraint_checks(constraint_results),
            "by_measurement_type": grouped_metrics(y, prediction, types),
            "by_measurement_type_ci": grouped_bootstrap(y, prediction, types, seed=args.seed),
            "by_source_dataset": grouped_metrics(y, prediction, datasets),
            "by_source_dataset_ci": grouped_bootstrap(y, prediction, datasets, seed=args.seed),
        }
        absolute_error = np.abs(y - prediction)
        extreme_indices = np.argsort(-absolute_error)[:10]
        split_result["extreme_errors"] = [
            {
                "truth": float(y[index]),
                "prediction": float(prediction[index]),
                "absolute_error": float(absolute_error[index]),
                "measurement_type": types[index],
                "source_dataset": datasets[index],
                "interval": [float(lower[index]), float(upper[index])],
                "input": contexts[index]["input"],
                "product": contexts[index]["product"],
                "reaction_id": contexts[index].get("reaction_id"),
            }
            for index in extreme_indices
        ]
        split_version = dataset_version(manifest, split)
        records = [
            PredictionRecord(
                task="yield",
                input={
                    "smiles": contexts[index]["input"],
                    "product": contexts[index]["product"],
                    "source_record_id": contexts[index].get("reaction_id"),
                    "dataset_id": contexts[index].get("dataset_id"),
                },
                candidates=[
                    {
                        "yield": float(prediction[index]),
                        "lower_10": float(lower[index]),
                        "upper_90": float(upper[index]),
                        "calibrated_lower_10": float(calibrated_lower[index]),
                        "calibrated_upper_90": float(calibrated_upper[index]),
                    }
                ],
                model_version=model_version,
                dataset_version=split_version,
                metadata={
                    "truth": float(y[index]),
                    "measurement_type": types[index],
                    "source_dataset": datasets[index],
                    "group_id": contexts[index].get("group_id"),
                },
            ).as_dict()
            for index in range(len(y))
        ]
        report = create_report(
            f"yield-ord-full:yield-baseline:{split}",
            "yield",
            model_version,
            split_version,
            split,
            {
                "overall": overall_ci,
                "intervals_10_90": intervals_ci,
                "interval_calibration_80": calibration,
                "constraint_checks": split_result["constraint_checks"],
                "by_measurement_type": split_result["by_measurement_type"],
                "by_measurement_type_ci": split_result["by_measurement_type_ci"],
                "by_source_dataset": split_result["by_source_dataset"],
                "by_source_dataset_ci": split_result["by_source_dataset_ci"],
            },
            predictions=records,
            metadata={
                "experiment": str(args.experiment),
                "model_path": str(args.experiment / "model.joblib"),
                "seed": args.seed,
                "max_examples": args.max_examples,
                "targets": {"yield_unit": "percent", "valid_range": [0, 100]},
            },
        )
        report_path = save_report(args.experiment, report, filename=f"report_{split}.json")
        split_result["report"] = str(report_path)
        result["splits"][split] = split_result
        if split == "test":
            args.predictions.parent.mkdir(parents=True, exist_ok=True)
            with args.predictions.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["truth", "prediction", "lower_10", "upper_90", "measurement_type", "source_dataset"])
                for index in range(len(y)):
                    writer.writerow(
                        [
                            float(y[index]),
                            float(prediction[index]),
                            float(lower[index]),
                            float(upper[index]),
                            types[index],
                            datasets[index],
                        ]
                    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "test_overall": result["splits"]["test"]["overall"],
                "test_intervals_10_90": result["splits"]["test"]["intervals_10_90"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
