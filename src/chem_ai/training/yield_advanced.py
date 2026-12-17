import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from chem_ai.datasets.ord import SPLITS
from chem_ai.evaluation.constraints import check_yield_prediction, summarize_constraint_checks
from chem_ai.evaluation.framework import (
    PredictionRecord,
    bootstrap_ci,
    create_report,
    dataset_version,
    regression_metrics,
    save_report,
)
from chem_ai.evaluation.yield_analysis import grouped_metrics, load_examples
from chem_ai.training.yield_baseline import read_manifest


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def run(args):
    manifest = read_manifest(args.data)
    splits = {}
    loaded = {}
    for split in SPLITS:
        x, y, types, datasets, contexts = load_examples(
            args.data,
            split,
            args.max_examples,
            args.seed,
        )
        splits[split] = (x, y, types, datasets, contexts)
        loaded[split] = {"count": len(y)}
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    model = HistGradientBoostingRegressor(
        max_iter=args.iterations,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        l2_regularization=1.0,
        max_features=args.max_features,
        early_stopping=False,
        random_state=args.seed,
    )
    model.fit(splits["train"][0], splits["train"][1])
    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, args.output / "model.joblib")
    metrics = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "args": vars(args),
        "dataset": {"revision": manifest["revision"], "splits": manifest["splits"]},
        "loaded": loaded,
        "model": {
            "type": "HistGradientBoostingRegressor",
            "iterations": args.iterations,
            "learning_rate": args.learning_rate,
            "max_leaf_nodes": args.max_leaf_nodes,
            "max_features": args.max_features,
        },
        "splits": {},
        "reports": {},
    }
    model_version = run_id
    for split in ("validation", "test"):
        x, y, types, datasets, contexts = splits[split]
        prediction = np.clip(model.predict(x), 0.0, 100.0)
        overall = bootstrap_ci(regression_metrics, y, prediction, n_boot=200, seed=args.seed)
        constraint_results = [check_yield_prediction(float(prediction[index])) for index in range(len(y))]
        split_metrics = {
            "overall": overall,
            "constraint_checks": summarize_constraint_checks(constraint_results),
            "by_measurement_type": grouped_metrics(y, prediction, types),
            "by_source_dataset": grouped_metrics(y, prediction, datasets),
        }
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
                candidates=[{"yield": float(prediction[index])}],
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
            f"yield-ord-full:yield-hgb-advanced:{split}",
            "yield",
            model_version,
            split_version,
            split,
            split_metrics,
            predictions=records,
            metadata={"experiment": str(args.output), "model": metrics["model"], "seed": args.seed},
        )
        report_path = save_report(args.output, report, filename=f"report_{split}.json")
        metrics["splits"][split] = split_metrics
        metrics["reports"][split] = str(report_path)
    metrics["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": run_id,
                "validation": metrics["splits"]["validation"]["overall"]["point"],
                "test": metrics["splits"]["test"]["overall"]["point"],
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train a HistGradientBoosting yield baseline on ORD data")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--output", type=Path, default=Path("experiments/yield-ord-full-local-hgb"))
    parser.add_argument("--max-examples", type=positive, default=10000)
    parser.add_argument("--iterations", type=positive, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-leaf-nodes", type=positive, default=31)
    parser.add_argument("--max-features", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
