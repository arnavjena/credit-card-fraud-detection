"""Replay the frozen model on the holdout and inspect missed fraud."""

from score import batch
from train import load, R
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def analyze():
    df = load()
    df = df[df.Time >= 129600].reset_index(drop=True)
    out, metrics = batch(df, joblib.load("model.joblib"))
    print(metrics)
    fraud = df[df.Class == 1].copy()
    fraud["caught"] = out.review.loc[fraud.index]
    fraud["band"] = pd.cut(
        fraud.Amount,
        [-1, 10, 100, 500, np.inf],
        labels=["0 to 10", ">10 to 100", ">100 to 500", ">500"],
    )
    detail = fraud.groupby(["band", "caught"], observed=False).Amount.agg(
        ["size", "sum", "max"]
    )
    print(detail)
    detail.to_csv(R / "errors.csv")
    p, r, _ = precision_recall_curve(df.Class, out.risk_score)
    imp = pd.read_csv(R / "importance.csv").head(6).iloc[::-1]
    navy = "#132e48"
    teal = "#007970"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c6d3dc",
            "xtick.color": navy,
            "ytick.color": navy,
            "font.size": 11,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.08, right=0.95, wspace=0.30, top=0.78, bottom=0.17)
    fig.text(
        0.065, 0.91, "Fraud review   /   Final 12 hours", weight="bold", fontsize=19
    )
    left.set_title("Precision and recall", loc="left", pad=12, weight="bold")
    left.step(r, p, where="post", color=teal, lw=2)
    point = (fraud.caught.mean(), fraud.caught.sum() / out.review.sum())
    left.scatter(*point, color="#db602d", s=75, zorder=4)
    left.annotate(
        f"{point[1]:.1%} precision\n{point[0]:.1%} recall",
        xy=point,
        xytext=(0.27, 0.53),
        arrowprops=dict(arrowstyle="->", color=navy),
    )
    left.set(xlim=(0, 1.01), ylim=(0, 1.04), xlabel="Recall", ylabel="Precision")
    for axis in [left.xaxis, left.yaxis]:
        axis.set_major_formatter(PercentFormatter(1))
    left.grid(axis="y", alpha=0.2)
    right.set_title("Feature importance", loc="left", pad=12, weight="bold")
    right.barh(imp.feature, imp.ap_drop, color=[navy] * 5 + [teal], height=0.6)
    right.set(xlim=(0, 0.65), xlabel="Mean drop in average precision after shuffling")
    for i, v in enumerate(imp.ap_drop):
        right.text(v + 0.01, i, f"{v:.3f}", va="center")
    fig.savefig(R / "holdout.png", dpi=160)


if __name__ == "__main__":
    analyze()
