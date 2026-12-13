# Operating a review queue

The demo emits batch counters to standard output. The following process is a proposal for an operational pilot. The repository has no live payment integration.

| When | Check | Response |
|---|---|---|
| Before scoring | Missing columns, negative amounts, nonfinite inputs, stale features or unexpected PCA version | Quarantine failed batches, preserve input order and investigate upstream changes. The scorer checks numeric inputs. Version and freshness checks require upstream metadata. |
| Every batch | Eligible count, capacity, overflow, alert rate, score p99 and median amount | Investigate any overflow. Escalate to the review lead before changing capacity. Never automatically decline overflow. |
| Daily | Compare score distribution, V14, V10, V12 and Amount against comparable hours and weekdays | Investigate upstream transformations first. Use historical variability to set control limits after collecting enough weeks. |
| Once outcomes mature | AP, precision, recall, fraud value captured, review delay and realized cost by cohort | Include unflagged outcomes. Audit a random sample if only reviewed cases have labels. Separate pending chargebacks from confirmed negatives. |
| Before a model change | Compare incumbent and candidate on rolling time windows under identical budgets | Record data hash, version, threshold and costs. Run in shadow mode, then obtain reviewer sign-off. Retain the prior model and cutoff for rollback. |

For the benchmark batch the alert rate was 0.0994%, score p99 was 0.0714, median Amount was 20 and overflow was zero. These are replay observations. A single window is insufficient to set production alarm thresholds.

In a pilot, join decisions to outcomes using pseudonymous event IDs in an access-controlled store. The demo row number is local to one file. Keep raw payments and customer identifiers out of Git and operational logs.
