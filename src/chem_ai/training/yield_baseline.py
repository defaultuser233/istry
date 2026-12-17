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
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from chem_ai.datasets.ord import SPLITS, sha256

FEATURE_SIZE = 2048
CONDITION_FEATURES = 6
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FEATURE_SIZE)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def read_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"File hash disagrees with manifest: {path}")
    return manifest


def numeric_value(value, unit, conversions):
    if value is None:
        return math.nan
    value = float(value)
    conversion = conversions.get(unit)
    if conversion is None:
        return value
    scale, offset = conversion
    return value * scale + offset


def condition_features(record):
    conditions = record.get("conditions") or {}
    temperature = conditions.get("temperature", {}).get("setpoint", {})
    pressure = conditions.get("pressure", {}).get("setpoint", {})
    times = (record.get("outcome") or {}).get("reaction_times") or []
    reaction_time = times[0] if times else {}
    values = [
        numeric_value(
            temperature.get("value"),
            temperature.get("unit"),
            {"FAHRENHEIT": (5 / 9, -32 * 5 / 9), "KELVIN": (1.0, -273.15)},
        ),
        numeric_value(
            pressure.get("value"),
            pressure.get("unit"),
            {
                "ATMOSPHERE": (1.01325, 0),
                "PSI": (0.0689476, 0),
                "KPSI": (68.9476, 0),
                "PASCAL": (1e-5, 0),
                "KILOPASCAL": (0.01, 0),
                "TORR": (0.00133322, 0),
                "MM_HG": (0.00133322, 0),
            },
        ),
        numeric_value(
            reaction_time.get("value"),
            reaction_time.get("unit"),
            {"DAY": (86400.0, 0), "HOUR": (3600.0, 0), "MINUTE": (60.0, 0)},
        ),
    ]
    values.extend([float(not math.isnan(value)) for value in values])
    return np.asarray(values, dtype=np.float32)


def fingerprint(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return np.asarray(FINGERPRINT.GetFingerprintAsNumPy(molecule), dtype=np.float32)


def examples_from_row(row):
    base = fingerprint(f"{row['input']}.{row['product']}")
    if base is None:
        return []
    examples = []
    for source in row.get("source_records", []):
        outcome = source.get("outcome") or {}
        for measurement in outcome.get("yields", []):
            value = measurement.get("value")
            if value is None or not 0 <= float(value) <= 100:
                continue
            features = np.concatenate((base, condition_features(source)))
            examples.append((features, float(value), measurement.get("details") or "unknown"))
    return examples


def load_examples(directory, split, limit, seed):
    path = directory / f"{split}.jsonl"
    rng = random.Random(seed + SPLITS.index(split))
    reservoir = []
    total = 0
    measurements = Counter()
    with path.open(encoding="utf-8") as file, rdBase.BlockLogs():
        for line in file:
            row = json.loads(line)
            for features, target, measurement_type in examples_from_row(row):
                total += 1
                measurements[measurement_type] += 1
                item = (features, target, measurement_type)
                if len(reservoir) < limit:
                    reservoir.append(item)
                else:
                    index = rng.randrange(total)
                    if index < limit:
                        reservoir[index] = item
    if not reservoir:
        raise ValueError(f"No valid yield measurements in {path}")
    x = np.stack([item[0] for item in reservoir])
    y = np.asarray([item[1] for item in reservoir], dtype=np.float32)
    return x, y, {"available": total, "loaded": len(reservoir), "measurement_types": dict(measurements)}


def metrics(model, x, y):
    prediction = np.clip(model.predict(x), 0, 100)
    correlation = spearmanr(y, prediction).statistic
    return {
        "count": int(len(y)),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(math.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
        "spearman": float(correlation) if math.isfinite(correlation) else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Train an ORD yield prediction Random Forest baseline")
    parser.add_argument("--data", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--output", type=Path, default=Path("experiments/yield-ord-full-local"))
    parser.add_argument("--max-examples", type=positive, default=100000)
    parser.add_argument("--trees", type=positive, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=-1)
    args = parser.parse_args()
    if args.workers == 0:
        parser.error("--workers cannot be zero")
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    manifest = read_manifest(args.data)
    loaded = {}
    data = {}
    for split in SPLITS:
        data[split] = load_examples(args.data, split, args.max_examples, args.seed)
        loaded[split] = data[split][2]
    model = RandomForestRegressor(
        n_estimators=args.trees,
        random_state=args.seed,
        n_jobs=args.workers,
        min_samples_leaf=2,
        max_features="sqrt",
    )
    model.fit(data["train"][0], data["train"][1])
    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, args.output / "model.joblib")
    result = {
        "run_id": run_id,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "dataset": manifest,
        "loaded": loaded,
        "features": {"morgan_bits": FEATURE_SIZE, "condition_features": CONDITION_FEATURES},
        "targets": {"yield_unit": "percent", "valid_range": [0, 100]},
        "metrics": {split: metrics(model, data[split][0], data[split][1]) for split in ("validation", "test")},
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
