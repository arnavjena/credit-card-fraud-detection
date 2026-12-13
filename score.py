"""Score a complete batch and emit operational counters."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fraud import features, select, scores


def batch(df, bundle):
    s = scores(bundle["model"], features(df))
    n = int(bundle["cap"] * len(s))
    mask = select(s, bundle["threshold"], n)
    result = pd.DataFrame(
        dict(row_number=np.arange(1, len(df) + 1), risk_score=s, review=mask)
    )
    metrics = dict(
        rows=len(df),
        eligible=int((s >= bundle["threshold"]).sum()),
        capacity=n,
        alerts=int(mask.sum()),
        alert_rate=mask.mean(),
        score_p99=np.quantile(s, 0.99),
        amount_median=float(df.Amount.astype(float).median()),
    )
    metrics["overflow"] = metrics["eligible"] - metrics["alerts"]
    return result, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Choose a separate output file")
    result, metrics = batch(pd.read_csv(args.input), joblib.load("model.joblib"))
    result.to_csv(args.output, index=False)
    print(json.dumps(metrics, indent=2))
