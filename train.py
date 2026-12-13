"""Rebuild model, metrics and diagnostic tables with time-ordered evaluation."""

import os

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "2"
from pathlib import Path
import hashlib, urllib.request, json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import average_precision_score, precision_recall_curve
from fraud import CAP, FEATURES, features, scores, select, evaluate, tune, losses

R = Path("reports")
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def load():
    p = Path("data/creditcard.csv")
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(URL, p)
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError(
                "Unexpected dataset checksum. Check the file before continuing."
            )
    return pd.read_csv(p)


def candidates(x, y):
    rng = np.random.default_rng(42)
    ids = np.r_[
        np.where(y)[0], rng.choice(np.where(~y)[0], 20 * y.sum(), replace=False)
    ]
    for name, weight in [("Logistic", None), ("Weighted logistic", "balanced")]:
        yield name, make_pipeline(
            StandardScaler(), LogisticRegression(class_weight=weight, max_iter=800)
        ).fit(x, y)
    yield "Isolation forest", IsolationForest(
        n_estimators=100, random_state=42, n_jobs=2
    ).fit(x[~y])
    yield "Undersampled forest", RandomForestClassifier(
        n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=2
    ).fit(x.iloc[ids], y[ids])
    yield "Weighted boosting", HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        max_iter=100,
        learning_rate=0.06,
        l2_regularization=2,
        class_weight={False: 1, True: 30},
        early_stopping=False,
        random_state=42,
    ).fit(x, y)


def labels(df):
    return df.Class.to_numpy(bool), df.Amount.to_numpy()


def run():
    R.mkdir(exist_ok=True)
    d = load()
    tr = d[d.Time < 86400]
    val = d[(d.Time >= 86400) & (d.Time < 129600)]
    test = d[d.Time >= 129600]
    audit = []
    for name, f in [("train", tr), ("validation", val), ("test", test)]:
        for label, g in f.groupby("Class"):
            audit.append(
                dict(
                    split=name,
                    label=label,
                    rows=len(g),
                    duplicates=g.duplicated().sum(),
                    missing=g.isna().sum().sum(),
                    median=g.Amount.median(),
                    total=g.Amount.sum(),
                    zero=(g.Amount == 0).sum(),
                )
            )
    pd.DataFrame(audit).to_csv(R / "audit.csv", index=False)
    x = features(val)
    y, a = labels(val)
    rows = []
    best = np.inf
    for name, model in candidates(features(tr), labels(tr)[0]):
        s = scores(model, x)
        threshold = tune(y, a, s)
        result = evaluate(y, a, select(s, threshold, int(CAP * len(s))))
        row = dict(
            model=name, ap=average_precision_score(y, s), threshold=threshold, **result
        )
        print(row, flush=True)
        rows.append(row)
        if result["cost"] < best:
            best = result["cost"]
            winner = dict(name=name, model=model, threshold=threshold, cap=CAP)
    pd.DataFrame(rows).to_csv(R / "validation.csv", index=False)
    joblib.dump(winner, "model.joblib", compress=3)
    x = features(test)
    y, a = labels(test)
    s = scores(winner["model"], x)
    flag = select(s, winner["threshold"], int(CAP * len(s)))
    ap = average_precision_score(y, s)
    print(winner["name"], ap, evaluate(y, a, flag), flush=True)
    policies = {
        "No reviews": np.zeros_like(flag),
        "Largest amounts": select(a, 0, int(flag.sum())),
        "Selected policy": flag,
    }
    rows = [dict(policy=k, **evaluate(y, a, v)) for k, v in policies.items()]
    keep = ~test.duplicated().to_numpy()
    rows.append(
        dict(
            policy="Unique test rows",
            **evaluate(
                y[keep],
                a[keep],
                select(s[keep], winner["threshold"], int(CAP * keep.sum())),
            )
        )
    )
    pd.DataFrame(rows).to_csv(R / "test.csv", index=False)
    pd.DataFrame(
        [
            dict(recovery=r, friction=f, **evaluate(y, a, flag, f, r))
            for r in [0.4, 0.8, 1]
            for f in [0, 4, 20, 100]
        ]
    ).to_csv(R / "scenarios.csv", index=False)
    p, rec, _ = precision_recall_curve(y, s)
    pd.DataFrame(dict(recall=rec, precision=p)).groupby("recall").precision.agg(
        ["min", "max"]
    ).to_csv(R / "curve.csv")
    hours = ((test.Time - 129600) // 3600).to_numpy(int)
    hourly = pd.DataFrame(
        [
            dict(
                hour=h,
                rows=int((hours == h).sum()),
                **evaluate(y[hours == h], a[hours == h], flag[hours == h])
            )
            for h in range(12)
        ]
    )
    hourly.to_csv(R / "hourly.csv", index=False)
    rng = np.random.default_rng(42)
    boot = rng.choice(hourly.saving, (5000, 12)).sum(axis=1)
    summary = dict(
        model=winner["name"],
        threshold=winner["threshold"],
        ap=ap,
        prevalence=y.mean(),
        saving_interval=np.percentile(boot, [2.5, 97.5]).tolist(),
    )
    (R / "summary.json").write_text(json.dumps(summary, indent=2))
    importance = []
    for col in FEATURES:
        perturbed = x.copy()
        drops = []
        for _ in range(3):
            perturbed[col] = rng.permutation(x[col].values)
            drops.append(
                ap - average_precision_score(y, scores(winner["model"], perturbed))
            )
        importance.append(dict(feature=col, ap_drop=np.mean(drops), sd=np.std(drops)))
    pd.DataFrame(importance).sort_values("ap_drop", ascending=False).to_csv(
        R / "importance.csv", index=False
    )


if __name__ == "__main__":
    run()
