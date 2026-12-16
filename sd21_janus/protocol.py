"""Fixed carrier selection, calibration and sign-based evaluation."""
import math
import random
import numpy as np


def selected_key(seed):
    rng = random.Random(seed)
    indices = rng.sample(list(range(8, 40)), 32)
    return indices, [rng.choice([-1, 1]) for _ in indices]


def rgb_objective(preservation, rgb):
    return preservation + rgb


def calibrate(scores, fpr=.01):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < fpr < 1:
        raise ValueError("Invalid clean calibration scores")
    tau = math.nextafter(float(np.sort(scores)[::-1][math.floor(len(scores) * fpr)]), math.inf)
    sigma = float(scores.std())
    if sigma <= 0:
        raise ValueError("Degenerate clean calibration")
    return tau, sigma, tau + sigma


def aggregate_detection(coordinates, signs, sizes=(1, 32), null=None, repeats=100, seed=20261029):
    q, key = np.asarray(coordinates), np.asarray(signs)
    if q.ndim != 2 or q.shape[1] != 32 or key.shape != (32,) or not np.isfinite(q).all() or not np.isin(key, [-1, 1]).all():
        raise ValueError("Invalid coordinates or key")
    if null is not None:
        null = np.asarray(null)
        if null.shape != q.shape or not np.isfinite(null).all():
            raise ValueError("Invalid null coordinates")
    def decode(x):
        return (np.where(x >= 0, 1, -1) == key).sum(-1)
    rows = []
    for size in sizes:
        if size < 1 or len(q) < size:
            continue
        rng = np.random.default_rng(seed + size)
        hits, false = [], []
        for _ in range(1 if size == 1 else repeats):
            ids = rng.permutation(len(q))[:len(q)//size*size].reshape(-1, size)
            hits.extend(decode(q[ids].mean(1)) >= 24)
            if null is not None:
                false.extend(decode(null[ids].mean(1)) >= 24)
        rows.append(dict(size=size, tpr=float(np.mean(hits)), fpr=float(np.mean(false)) if false else None,
                         groups_per_partition=len(ids), partitions=1 if size == 1 else repeats))
    return rows
