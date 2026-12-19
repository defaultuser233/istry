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
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, r2_score

from chem_ai.datasets.ord import SPLITS


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def meaningful_condition(condition):
    if not isinstance(condition, dict):
        return False
    return any(condition.get(key) for key in ("reagents", "catalysts", "solvents", "temperature_c", "time_hours"))


def make_example(row, condition):
    reagents = sorted(set(condition.get("reagents") or []) | set(condition.get("catalysts") or []))
    return {
        "product": row["input"],
        "reactants": row["product"],
        "solvents": sorted(set(condition.get("solvents") or [])),
        "reagents": reagents,
        "temperature_c": condition.get("temperature_c"),
        "time_hours": condition.get("time_hours"),
    }


def load_examples(path, limit, seed, max_variants=8):
    rng = random.Random(seed)
    examples = []
    total = 0
    with path.open(encoding="utf-8") as file, rdBase.BlockLogs():
        for line in file:
            row = json.loads(line)
            variants = row.get("condition_variants")
            if not variants:
                conditions = row.get("conditions") or {}
                variants = [conditions] if meaningful_condition(conditions) else []
            for condition in variants[:max_variants]:
                if not meaningful_condition(condition):
                    continue
                example = make_example(row, condition)
                total += 1
                if len(examples) < limit:
                    examples.append(example)
                else:
                    index = rng.randrange(total)
                    if index < limit:
                        examples[index] = example
    if not examples:
        raise ValueError(f"No condition examples in {path}")
    return examples, total


def fingerprint(smiles, generator, n_bits):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    values = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), values)
    return values


_CACHE: dict[tuple[str, int, int], np.ndarray] = {}
_GENERATORS: dict[tuple[int, int], object] = {}


def smiles_bits(smiles, radius, n_bits):
    key = (smiles, radius, n_bits)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    generator_key = (radius, n_bits)
    generator = _GENERATORS.get(generator_key)
    if generator is None:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        _GENERATORS[generator_key] = generator
    values = fingerprint(smiles, generator, n_bits)
    if len(_CACHE) < 120000:
        _CACHE[key] = values
    return values


def example_bits(product, reactants, radius, n_bits):
    product_bits = smiles_bits(product, radius, n_bits)
    if product_bits is None:
        return None
    reactant_bits = smiles_bits(reactants, radius, n_bits)
    if reactant_bits is None:
        return None
    return np.concatenate((product_bits, reactant_bits))


def build_sparse_matrix(examples, radius, n_bits):
    indices = []
    indptr = [0]
    valid_rows = []
    for index, example in enumerate(examples):
        bits = example_bits(example["product"], example["reactants"], radius, n_bits)
        if bits is None:
            continue
        columns = np.flatnonzero(bits)
        indices.extend(columns.tolist())
        indptr.append(len(indices))
        valid_rows.append(index)
    data = np.ones((len(indices),), dtype=np.float32)
    matrix = sparse.csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(valid_rows), 2 * n_bits),
    )
    return matrix, valid_rows


def load_condition_bundle(path):
    return joblib.load(path)


def condition_features(bundle, product_smiles, reactants_smiles):
    feature = bundle["feature"]
    bits = example_bits(product_smiles, reactants_smiles, feature["radius"], feature["n_bits"])
    if bits is None:
        return None
    columns = np.flatnonzero(bits)
    data = np.ones((len(columns),), dtype=np.float32)
    return sparse.csr_matrix(
        (data, columns.astype(np.int32), np.asarray([0, len(columns)], dtype=np.int32)),
        shape=(1, 2 * feature["n_bits"]),
    )


def fit_label_models(matrix, labels, targets, seed):
    models = []
    positives = 0
    for column, label in enumerate(labels):
        y = targets[:, column]
        count = int(y.sum())
        positives += count
        if count == 0 or count == len(y):
            models.append(None)
            continue
        model = LogisticRegression(
            solver="lbfgs",
            alpha=1.0,
            max_iter=200,
            tol=1e-3,
            random_state=seed,
        ).fit(matrix, y)
        models.append(model)
    return models, positives


def indicator_matrix(examples, labels, key):
    index = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(examples), len(labels)), dtype=np.int8)
    for row_index, example in enumerate(examples):
        for label in example[key]:
            position = index.get(label)
            if position is not None:
                matrix[row_index, position] = 1
    return matrix


def predict_probabilities(models, matrix):
    columns = []
    for model in models:
        if model is None:
            columns.append(np.zeros((matrix.shape[0],), dtype=np.float32))
        else:
            columns.append(model.predict_proba(matrix)[:, 1])
    return np.column_stack(columns) if columns else np.zeros((matrix.shape[0], 0), dtype=np.float32)


def ranking_hit(probabilities, truth, top_k):
    hits = []
    for row_index in range(len(truth)):
        truth_labels = np.flatnonzero(truth[row_index])
        if len(truth_labels) == 0:
            continue
        order = np.argsort(-probabilities[row_index])[:top_k]
        hits.append(bool(truth[row_index, order].sum() > 0))
    return float(np.mean(hits)) if hits else 0.0


def numeric_rows(examples, valid_rows, matrix, key, transform):
    valid_row_map = {original: row for row, original in enumerate(valid_rows)}
    rows = []
    targets = []
    for original_index, example in enumerate(examples):
        value = example[key]
        if value is None or not math.isfinite(float(value)):
            continue
        mapped = transform(float(value))
        if not math.isfinite(mapped):
            continue
        row = valid_row_map.get(original_index)
        if row is None:
            continue
        rows.append(row)
        targets.append(mapped)
    return rows, np.asarray(targets, dtype=np.float32)


def fit_numeric(examples, valid_rows, matrix, key, transform):
    rows, targets = numeric_rows(examples, valid_rows, matrix, key, transform)
    if len(targets) < 10:
        return None
    mean = float(targets.mean())
    std = float(targets.std())
    if not math.isfinite(std) or std < 1e-6:
        std = 1.0
    standardized = (targets - mean) / std
    model = Ridge(alpha=1.0, solver="lsqr").fit(matrix[rows], standardized)
    return {"model": model, "mean": mean, "std": std, "count": len(targets)}


def evaluate_numeric(model, examples, valid_rows, matrix, key, transform, inverse):
    if model is None:
        return {"count": 0}
    rows, _ = numeric_rows(examples, valid_rows, matrix, key, lambda value: value)
    if not rows:
        return {"count": 0}
    predicted = model["model"].predict(matrix[rows]) * model["std"] + model["mean"]
    predicted = inverse(predicted)
    truth = np.asarray([float(examples[valid_rows[row_number]][key]) for row_number in rows], dtype=np.float32)
    return {
        "count": len(truth),
        "mae": float(mean_absolute_error(truth, predicted)),
        "rmse": float(math.sqrt(np.mean((truth - predicted) ** 2))),
        "r2": float(r2_score(truth, predicted)) if len(truth) > 1 else None,
    }


def top_predictions(probabilities, labels, top_k, min_probability=0.1):
    result = []
    for row in probabilities:
        order = np.argsort(-row)[:top_k]
        entries = []
        for position in order:
            label = labels[position]
            probability = float(row[position])
            if probability < min_probability:
                continue
            entries.append({"smiles": label, "probability": round(probability, 4)})
        result.append(entries)
    return result


def predict_conditions(bundle, product_smiles, reactants_smiles, top_k=3, min_probability=0.1):
    matrix = condition_features(bundle, product_smiles, reactants_smiles)
    if matrix is None:
        return None
    solvents = predict_probabilities(bundle["solvent_models"], matrix)
    reagents = predict_probabilities(bundle["reagent_models"], matrix)
    output = {
        "solvents": top_predictions(solvents, bundle["solvent_labels"], top_k)[0] if bundle["solvent_labels"] else [],
        "reagents_catalysts": top_predictions(reagents, bundle["reagent_labels"], top_k)[0]
        if bundle["reagent_labels"]
        else [],
        "temperature_c": None,
        "time_hours": None,
        "note": "Suggested conditions predicted from ORD statistics; not experimentally verified.",
    }
    temperature = bundle.get("temperature")
    if temperature and temperature.get("model") is not None:
        value = float(temperature["model"].predict(matrix)[0] * temperature["std"] + temperature["mean"])
        low, high = bundle.get("temperature_range", [-50.0, 300.0])
        output["temperature_c"] = round(float(np.clip(value, low, high)), 1)
    time_model = bundle.get("time_hours_log1p")
    if time_model and time_model.get("model") is not None:
        value = float(time_model["model"].predict(matrix)[0] * time_model["std"] + time_model["mean"])
        hours = math.expm1(float(np.clip(value, -5.0, 8.0)))
        low, high = bundle.get("time_hours_range", [0.0, 168.0])
        output["time_hours"] = round(float(np.clip(hours, low, high)), 2)
    return output


def run(args):
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    root = args.data
    splits = {}
    total = {}
    for index, split in enumerate(SPLITS):
        limit = args.max_examples if split == "train" else args.max_eval_examples
        splits[split], total[split] = load_examples(
            root / f"{split}.jsonl",
            limit,
            args.seed + index,
            max_variants=args.max_variants,
        )
    train = splits["train"]
    solvent_counts = Counter(label for example in train for label in example["solvents"])
    reagent_counts = Counter(label for example in train for label in example["reagents"])
    solvent_labels = [
        label for label, count in solvent_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    reagent_labels = [
        label for label, count in reagent_counts.most_common(args.top_labels) if count >= args.min_label_count
    ]
    if not solvent_labels and not reagent_labels:
        raise ValueError("No repeated condition labels")
    matrices = {}
    valid_rows = {}
    for split, examples in splits.items():
        matrices[split], valid_rows[split] = build_sparse_matrix(examples, args.radius, args.n_bits)
    train_matrix = matrices["train"]
    train_rows = valid_rows["train"]
    train_valid = [train[i] for i in train_rows]
    split_examples = {split: [examples[i] for i in valid_rows[split]] for split, examples in splits.items()}
    solvent_targets = indicator_matrix(split_examples["train"], solvent_labels, "solvents")
    reagent_targets = indicator_matrix(split_examples["train"], reagent_labels, "reagents")
    solvent_models, solvent_positive = fit_label_models(train_matrix, solvent_labels, solvent_targets, args.seed)
    reagent_models, reagent_positive = fit_label_models(train_matrix, reagent_labels, reagent_targets, args.seed)

    def temperature_transform(value):
        return value

    def temperature_inverse(values):
        return values

    def time_transform(value):
        return math.log1p(value) if value >= 0 else float("nan")

    def time_inverse(values):
        return np.maximum(np.expm1(np.clip(values, -5.0, 8.0)), 0.0)

    temperature_model = fit_numeric(train_valid, train_rows, train_matrix, "temperature_c", temperature_transform)
    time_model = fit_numeric(train_valid, train_rows, train_matrix, "time_hours", time_transform)

    metrics = {"solvents": {}, "reagents_catalysts": {}, "numeric": {}}
    for split in ("validation", "test"):
        if not split_examples[split]:
            continue
        solvent_truth = indicator_matrix(split_examples[split], solvent_labels, "solvents")
        reagent_truth = indicator_matrix(split_examples[split], reagent_labels, "reagents")
        solvent_prob = predict_probabilities(solvent_models, matrices[split])
        reagent_prob = predict_probabilities(reagent_models, matrices[split])
        metrics["solvents"][split] = {
            "count": len(split_examples[split]),
            f"top{args.top_k}_hit": ranking_hit(solvent_prob, solvent_truth, args.top_k),
            "micro_f1": float(
                f1_score(solvent_truth, (solvent_prob >= 0.5).astype(np.int8), average="micro", zero_division=0)
            ),
        }
        metrics["reagents_catalysts"][split] = {
            "count": len(split_examples[split]),
            f"top{args.top_k}_hit": ranking_hit(reagent_prob, reagent_truth, args.top_k),
            "micro_f1": float(
                f1_score(reagent_truth, (reagent_prob >= 0.5).astype(np.int8), average="micro", zero_division=0)
            ),
        }
        metrics["numeric"][split] = {
            "temperature_c": evaluate_numeric(
                temperature_model,
                splits[split],
                valid_rows[split],
                matrices[split],
                "temperature_c",
                temperature_transform,
                temperature_inverse,
            ),
            "time_hours": evaluate_numeric(
                time_model,
                splits[split],
                valid_rows[split],
                matrices[split],
                "time_hours",
                time_transform,
                time_inverse,
            ),
        }

    all_temperature = [
        float(example["temperature_c"])
        for example in splits["train"]
        if example["temperature_c"] is not None and math.isfinite(float(example["temperature_c"]))
    ]
    all_time = [
        float(example["time_hours"])
        for example in splits["train"]
        if example["time_hours"] is not None
        and math.isfinite(float(example["time_hours"]))
        and float(example["time_hours"]) >= 0
    ]
    bundle = {
        "version": run_id,
        "feature": {"radius": args.radius, "n_bits": args.n_bits},
        "solvent_labels": solvent_labels,
        "reagent_labels": reagent_labels,
        "solvent_models": solvent_models,
        "reagent_models": reagent_models,
        "temperature": temperature_model,
        "time_hours_log1p": time_model,
        "temperature_range": [
            float(np.percentile(all_temperature, 1)) if all_temperature else -50.0,
            float(np.percentile(all_temperature, 99)) if all_temperature else 300.0,
        ],
        "time_hours_range": [
            0.0,
            float(np.percentile(all_time, 99)) if all_time else 168.0,
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, args.output / "condition_model.joblib", compress=3)
    metrics_document = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "args": vars(args),
        "dataset": str(root),
        "total_examples": total,
        "loaded_examples": {split: len(splits[split]) for split in SPLITS},
        "label_vocab": {"solvents": solvent_labels, "reagents_catalysts": reagent_labels},
        "positive_label_counts": {"solvents": solvent_positive, "reagents_catalysts": reagent_positive},
        "metrics": metrics,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics_document, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (args.output / "run.json").write_text(
        json.dumps({"run_id": run_id, "args": vars(args), "model": bundle["feature"]}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics_document["metrics"], indent=2, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train an ORD reaction-condition predictor for retrosynthesis")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-retro-v3"))
    parser.add_argument("--output", type=Path, default=Path("experiments/condition-retro-v1"))
    parser.add_argument("--max-examples", type=positive, default=100000)
    parser.add_argument("--max-eval-examples", type=positive, default=10000)
    parser.add_argument("--max-variants", type=positive, default=4)
    parser.add_argument("--top-labels", type=positive, default=15)
    parser.add_argument("--min-label-count", type=positive, default=20)
    parser.add_argument("--top-k", type=positive, default=3)
    parser.add_argument("--n-bits", type=positive, default=1024)
    parser.add_argument("--radius", type=positive, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
