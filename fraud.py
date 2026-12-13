"""Shared data contract and batch decision rule."""

import numpy as np
import pandas as pd

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
CAP = 0.003


def features(frame):
    if frame.empty or not frame.columns.is_unique or not set(FEATURES) <= set(frame):
        raise ValueError(
            "Expected a nonempty batch with unique V1..V28 and Amount columns"
        )
    x = frame[FEATURES].astype(float)
    if not np.isfinite(x).all().all() or (x.Amount < 0).any():
        raise ValueError("Invalid or missing value, or negative Amount")
    x.Amount = np.log1p(x.Amount)
    return x


def scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return -model.score_samples(x)


def select(s, threshold, limit):
    order = np.argsort(-np.asarray(s), kind="stable")
    eligible = order[s[order] >= threshold]
    mask = np.zeros(len(s), dtype=bool)
    mask[eligible[:limit]] = True
    return mask


def losses(y, a, flag, friction=4, recovery=0.8):
    return flag.astype(float) + friction * (flag & ~y) + a * y * (1 - recovery * flag)


def evaluate(y, a, flag, friction=4, recovery=0.8):
    tp = int((flag & y).sum())
    cost = losses(y, a, flag, friction, recovery).sum()
    return dict(
        alerts=int(flag.sum()),
        tp=tp,
        fp=int(flag.sum() - tp),
        fn=int(y.sum() - tp),
        tn=int((~y & ~flag).sum()),
        precision=tp / max(1, int(flag.sum())),
        recall=tp / max(1, int(y.sum())),
        value_recall=a[y & flag].sum() / max(1e-10, a[y].sum()),
        cost=round(cost, 2),
        saving=round(a[y].sum() - cost, 2),
    )


def tune(y, a, s):
    """Search every distinct feasible cutoff, including an empty queue."""
    limit = int(CAP * len(y))
    order = np.argsort(-s, kind="stable")[:limit]
    gain = 0.8 * a[order] * y[order] - 1 - 4 * (~y[order])
    ends = np.r_[s[order][:-1] != s[order][1:], True] if limit else np.array([], bool)
    best = np.argmax(np.r_[0, np.where(ends, gain.cumsum(), -np.inf)])
    return float(s[order[best - 1]]) if best else np.inf
