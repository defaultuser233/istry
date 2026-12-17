from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

EVALUATION_VERSION = "evaluation-v1"


@dataclass
class PredictionRecord:
    task: str
    input: dict
    candidates: list[dict] = field(default_factory=list)
    model_version: str | None = None
    dataset_version: str | None = None
    validation_status: str = "unvalidated"
    metadata: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def regression_metrics(truth, prediction):
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("truth and prediction must be non-empty and have the same shape")
    correlation = spearmanr(truth, prediction).statistic
    return {
        "count": int(truth.size),
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(math.sqrt(mean_squared_error(truth, prediction))),
        "r2": float(r2_score(truth, prediction)),
        "spearman": float(correlation) if math.isfinite(correlation) else None,
    }


def interval_metrics(truth, lower, upper):
    truth = np.asarray(truth, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if truth.shape != lower.shape or truth.shape != upper.shape or truth.size == 0:
        raise ValueError("truth and interval bounds must be non-empty and have matching shapes")
    if np.any(upper < lower):
        raise ValueError("upper bound must be >= lower bound")
    return {
        "count": int(truth.size),
        "coverage": float(np.mean((truth >= lower) & (truth <= upper))),
        "mean_width": float(np.mean(upper - lower)),
    }


def rate_metrics(flags):
    flags = np.asarray(flags, dtype=bool)
    if flags.size == 0:
        raise ValueError("flags must be non-empty")
    return {
        "count": int(flags.size),
        "count_true": int(flags.sum()),
        "rate": float(flags.mean()),
    }


def binary_metrics(truth, scores, threshold=0.5):
    truth = np.asarray(truth, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if truth.shape != scores.shape or truth.size == 0:
        raise ValueError("truth and scores must be non-empty and have the same shape")
    predicted = scores >= threshold
    tp = int(np.sum(predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "count": int(truth.size),
        "accuracy": (tp + tn) / truth.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def bootstrap_ci(metric_fn, *arrays, n_boot=200, seed=42, confidence=0.95):
    if not arrays:
        raise ValueError("bootstrap_ci needs at least one array")
    arrays = [np.asarray(array) for array in arrays]
    count = arrays[0].shape[0] if arrays[0].ndim else 1
    if count == 0 or any(array.shape[0] != count for array in arrays):
        raise ValueError("All arrays must have the same non-empty length")
    point = metric_fn(*arrays)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        indices = rng.integers(0, count, count)
        try:
            samples.append(metric_fn(*(array[indices] for array in arrays)))
        except ValueError:
            continue
    alpha = (1.0 - confidence) / 2.0
    intervals = {}
    for key, value in point.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        values = np.asarray(
            [
                sample[key]
                for sample in samples
                if isinstance(sample.get(key), (int, float)) and sample[key] is not None and math.isfinite(sample[key])
            ],
            dtype=float,
        )
        if values.size:
            intervals[key] = [float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))]
    return {
        "point": point,
        "confidence": float(confidence),
        "n_boot": len(samples),
        "intervals": intervals,
    }


def dataset_version(manifest, split=None):
    revision = manifest.get("revision") or manifest.get("input_revision") or manifest.get("data_revision") or "unknown"
    if split and split in manifest.get("splits", {}):
        digest = manifest["splits"][split].get("sha256", "")[:12]
        return f"{revision}:{split}:{digest}"
    return str(revision)


def create_report(report_id, task, model_version, dataset_version, split, metrics, predictions=None, metadata=None):
    return {
        "report_version": EVALUATION_VERSION,
        "report_id": report_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "model_version": model_version,
        "dataset_version": dataset_version,
        "split": split,
        "metrics": metrics,
        "predictions": predictions or [],
        "metadata": metadata or {},
    }


def save_report(directory, report, filename="report.json"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
