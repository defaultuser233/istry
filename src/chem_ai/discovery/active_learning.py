import math

import numpy as np


def _top_indices(scores, count):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or count < 1 or count > scores.size:
        raise ValueError("Invalid score array or selection count")
    return np.argsort(-scores, kind="stable")[:count].tolist()


def uncertainty_sampling(probabilities, count):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        raise ValueError("probabilities must be a non-empty [N, C] matrix")
    clipped = np.clip(probabilities, 1e-12, 1.0)
    entropy = -(clipped * np.log(clipped)).sum(axis=1)
    return _top_indices(entropy, count)


def query_by_committee(committee_predictions, count):
    predictions = np.asarray(committee_predictions, dtype=float)
    if predictions.ndim != 2 or predictions.shape[0] < 2:
        raise ValueError("committee_predictions must be [M>=2, N]")
    disagreement = predictions.std(axis=0)
    return _top_indices(disagreement, count)


def expected_improvement(mean, std, best=None, xi=0.01):
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if mean.ndim != 1 or mean.shape != std.shape or mean.size == 0:
        raise ValueError("mean and std must be matching non-empty 1-D arrays")
    if best is None:
        best = float(mean.max())
    floor = np.maximum(std, 1e-12)
    improvement = mean - best - xi
    z = improvement / floor
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return improvement * cdf + floor * pdf


def expected_improvement_sampling(mean, std, count, best=None, xi=0.01):
    return _top_indices(expected_improvement(mean, std, best, xi), count)


def _pairwise_distances(features, metric):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty [N, D] matrix")
    if metric == "euclidean":
        squared = ((features[:, None, :] - features[None, :, :]) ** 2).sum(axis=-1)
        return np.sqrt(squared)
    if metric == "tanimoto":
        intersection = features @ features.T
        union = features.sum(axis=1, keepdims=True) + features.sum(axis=1, keepdims=True).T - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        return 1.0 - similarity
    raise ValueError(f"Unknown metric: {metric}")


def diversity_sampling(features, count, metric="tanimoto", initial_indices=None):
    features = np.asarray(features, dtype=float)
    distances = _pairwise_distances(features, metric)
    if count < 1 or count > len(features):
        raise ValueError("Invalid selection count")
    selected = list(initial_indices or [])
    if len(selected) >= count:
        return selected[:count]
    if not selected:
        selected.append(0)
    while len(selected) < count:
        min_distance = distances[:, selected].min(axis=1)
        min_distance[selected] = -1.0
        selected.append(int(np.argmax(min_distance)))
    return selected
