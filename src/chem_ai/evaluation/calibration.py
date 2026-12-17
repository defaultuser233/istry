import math

import numpy as np
from sklearn.linear_model import LogisticRegression


def expected_calibration_error(probabilities, labels, bins=10):
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    labels = np.asarray(labels, dtype=float).ravel()
    if probabilities.shape != labels.shape or probabilities.size == 0:
        raise ValueError("probabilities and labels must be non-empty and aligned")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    rows = []
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
        else:
            mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(probabilities[mask].mean())
        accuracy = float(labels[mask].mean())
        weight = count / probabilities.size
        ece += weight * abs(accuracy - confidence)
        rows.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_confidence": confidence,
                "mean_label": accuracy,
            }
        )
    return {"ece": float(ece), "count": int(probabilities.size), "bins": rows}


def interval_required_scale(truth, point, lower, upper):
    truth = np.asarray(truth, dtype=float)
    point = np.asarray(point, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if not (truth.shape == point.shape == lower.shape == upper.shape) or truth.size == 0:
        raise ValueError("truth, point and interval bounds must be non-empty and aligned")
    left_width = np.maximum(point - lower, 0.0)
    right_width = np.maximum(upper - point, 0.0)
    required = np.zeros_like(truth)
    left_mask = truth < point
    right_mask = truth > point
    required[left_mask] = (point[left_mask] - truth[left_mask]) / np.maximum(left_width[left_mask], 1e-9)
    required[right_mask] = (truth[right_mask] - point[right_mask]) / np.maximum(
        right_width[right_mask],
        1e-9,
    )
    required[(left_width <= 0) & left_mask] = np.inf
    required[(right_width <= 0) & right_mask] = np.inf
    return required


def calibrate_interval_scale(truth, point, lower, upper, target_coverage=0.8):
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")
    required = interval_required_scale(truth, point, lower, upper)
    quantile = float(np.quantile(required, target_coverage))
    if not math.isfinite(quantile):
        finite = required[np.isfinite(required)]
        quantile = float(finite.max()) if finite.size else 1.0
    return {
        "scale": max(quantile, 1.0),
        "target_coverage": float(target_coverage),
        "calibration_coverage": float(np.mean(required <= max(quantile, 1.0))),
        "count": int(required.size),
    }


def apply_interval_scale(point, lower, upper, scale, minimum=None, maximum=None):
    point = np.asarray(point, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    calibrated_lower = point - (point - lower) * scale
    calibrated_upper = point + (upper - point) * scale
    if minimum is not None:
        calibrated_lower = np.maximum(calibrated_lower, minimum)
    if maximum is not None:
        calibrated_upper = np.minimum(calibrated_upper, maximum)
    return np.minimum(calibrated_lower, calibrated_upper), np.maximum(calibrated_lower, calibrated_upper)


def platt_calibrate(calibration_probabilities, calibration_labels, probabilities):
    calibration_probabilities = np.asarray(calibration_probabilities, dtype=float)
    calibration_labels = np.asarray(calibration_labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if calibration_probabilities.ndim == 1:
        calibration_probabilities = calibration_probabilities[:, None]
        calibration_labels = calibration_labels[:, None]
    if probabilities.ndim == 1:
        probabilities = probabilities[:, None]
    if calibration_probabilities.shape != calibration_labels.shape:
        raise ValueError("calibration probabilities and labels must be aligned")
    if probabilities.shape[1] != calibration_probabilities.shape[1]:
        raise ValueError("calibration and target probability columns must match")
    calibrated = np.zeros_like(probabilities, dtype=float)
    for column in range(calibration_probabilities.shape[1]):
        labels = calibration_labels[:, column]
        if labels.size == 0 or labels.min() == labels.max():
            calibrated[:, column] = probabilities[:, column]
            continue
        model = LogisticRegression(solver="lbfgs").fit(
            calibration_probabilities[:, [column]],
            labels.astype(int),
        )
        calibrated[:, column] = model.predict_proba(probabilities[:, [column]])[:, 1]
    return calibrated
