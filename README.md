# Credit card fraud detection under a review budget

**Which payments should a team investigate if it can review at most 3 per 1,000 transactions?**

On the last 92,576 transactions, the model recommended **92 reviews**. The queue contained **82 of 115 frauds** and **10 legitimate payments**. Four missed payments above 500 accounted for 58.8% of missed fraud value. That concentration makes a value-aware ranker the next experiment worth running.

[Worked notebook](analysis.ipynb) · [Validation results](reports/validation.csv) · [Cost scenarios](reports/scenarios.csv) · [Monitoring plan](MONITORING.md)

![Precision and recall at the selected threshold and effect of shuffling six leading features](reports/holdout.png)

## Decision and evidence

The model assigns a risk score to each row. A batch goes to manual review in descending score order down to a validation-selected cutoff of 0.934095255615452, subject to a cap of floor(0.003 × batch size). Ties follow input order. Scores are uncalibrated. The cutoff does **not** mean a 93.4% chance of fraud. No payment is automatically declined.

| Final 12 hours | Result |
|---|---:|
| Average precision (AP) | 0.7813 |
| Fraud prevalence | 0.1242% |
| Precision, share of alerts that were fraud | 89.13% |
| Recall, share of frauds flagged | 71.30% |
| Share of fraud amount flagged | 64.24% |
| Missed frauds / correctly unflagged legitimate payments | 33 / 92,451 |
| Reviews used / allowed | 92 / 277 |

Always approving would give 99.88% accuracy on this batch and miss every fraud. AP summarizes ranking across thresholds. The operating decision uses simulated cost because the amount at risk varies by transaction.

## Reproduce locally

Use Python 3.12 from the repository root. On Windows PowerShell run the first two lines below. On macOS or Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate` instead.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo.py
python score.py demo.csv scores.csv
```

The demo generates 1,000 artificial rows to test queue limits. It has no labels and supplies no performance evidence. Expect four eligible rows, three reviews and one overflow with the included model. Only load joblib files from trusted sources. To rebuild the model from source before loading it, run training first.

```shell
python train.py
python diagnostics.py
```

Training downloads the CSV on first use, verifies SHA-256, fits five candidates and replaces the model and evaluation tables. Diagnostics replays the frozen model and generates the plot and amount breakdown. View the executed notebook on GitHub or install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab analysis.ipynb`. The README records the original experiment. Rerun notebook cells after changing the training recipe.

For a custom batch supply V1 through V28 and nonnegative Amount in the same representation as the source. Extra columns are ignored. Output contains a one-based data row number, risk score and review flag in original input order. Sort flagged rows by descending score to form the queue. An entire batch must arrive before selection. Batches smaller than 334 rows have zero capacity. Combine small batches before scoring.

## Data and validation design

[ULB Machine Learning Group and Worldline dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [TensorFlow mirror documentation](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) · [CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

The benchmark covers roughly two days of European card transactions in September 2013. The raw CSV stays local in data/creditcard.csv. Refer to the source for terms and attribution. See also Dal Pozzolo et al., [Calibrating Probability with Undersampling for Unbalanced Classification](https://doi.org/10.1109/SSCI.2015.33).

| Elapsed hours | Role | Transactions | Frauds |
|---|---|---:|---:|
| 0–24 | Fit | 144,786 | 281 |
| 24–36 | Pick model and cutoff | 47,445 | 96 |
| 36–48 | Final evaluation | 92,576 | 115 |

Time defines half-open windows. Equal timestamps stay together. Class is the target. Predictors are anonymized PCA components and log(1 + Amount). Scaling and sampling use training data only. The original PCA fitting process cannot be audited here. This replay assumes the earlier labels are available immediately. Real chargeback delays would require a gap.

The [audit](reports/audit.csv) found 492 frauds among 284,807 rows, zero missing cells and 1,081 exact repeats. There is no unique transaction identifier. Retaining repeated purchases preserves observed traffic. Removing exact repeats from the test batch alone gave 89.01% precision and 71.05% recall. This sensitivity check leaves training duplicates in place. Zero amounts remain because 27 are labeled fraud.

## Why boosting won

Each candidate got its own cost-minimizing threshold on the unresampled validation window, including the option of reviewing nothing. The final window played no role in selection.

| Validation model | AP | Reviews | False alerts | Simulated cost |
|---|---:|---:|---:|---:|
| Logistic regression | 0.7053 | 89 | 22 | 7,616.03 |
| Balanced logistic regression | **0.8040** | 95 | 19 | 6,668.50 |
| Isolation forest | 0.2829 | 115 | 77 | 9,009.49 |
| Undersampled random forest | 0.7873 | 107 | 29 | 6,637.50 |
| Weighted histogram gradient boosting | 0.7951 | 91 | 16 | **6,603.13** |

Balanced logistic ranked best by AP. Boosting covered slightly more fraud value with fewer false alerts. Its cost lead over the forest was just 34.37 units. More time windows are needed to establish a consistent advantage.

The forest kept all training frauds and sampled 20 legitimate payments per fraud without replacement. Isolation Forest learned from legitimate rows only. Boosting gave each positive 30 times the training weight, a fixed modeling choice. These weights differ from the costs used to select a queue.

## Cost assumptions and failure analysis

All amounts use the dataset's monetary units. Assume every unreviewed fraud loses its entire amount, intervention recovers 80% of flagged fraud value, each review costs 1 and each false alert costs an additional 4. These are hypothetical inputs.

**Cost = missed fraud amount + 20% of flagged fraud amount + reviews + 4 × false alerts.**

| Test policy | Fraud detected | Cost | Savings versus no review |
|---|---:|---:|---:|
| No review | 0 | 16,413.23 | 0 |
| Review 92 largest payments | 0 | 16,873.23 | −460.00 |
| Review model queue | 82 | 8,110.37 | 8,302.86 |

The 50.6% modeled reduction is a simulation. The data contains no actual intervention outcomes. At 40% recovery with the same queue and friction, savings fall to 4,085.43. The [scenario grid](reports/scenarios.csv) keeps the policy fixed. Resampling 12 hourly totals with replacement 5,000 times gave a descriptive 2.5–97.5 percentile range of 4,762–12,131. Twelve potentially dependent hours cannot establish long-term returns.

Of 5,869.66 missed units, 3,450.77 came from four frauds above 500. By contrast, 15 missed frauds of 10 or less totaled only 44.09. A future experiment could calibrate probabilities on a separate window and rank by expected recoverable value minus intervention costs. Compare against the frozen policy on fresh data.

[Permutation importance](reports/importance.csv) measures the AP drop after shuffling one input three times. V14 had the largest mean effect (0.532), followed by V10 and V12. This measures model reliance. Anonymous inputs cannot establish causes or support customer-facing explanations. Test diagnostics were computed after selection.

## Scope

This is an offline benchmark. Raw card details cannot be converted to the original PCA inputs with the information supplied. There are no account identifiers to check repeated customers across splits, no reliable fairness attributes and too little history for seasonality. Deployment would require fresh data, a verified feature pipeline, mature labels, human oversight and prospective evaluation.
