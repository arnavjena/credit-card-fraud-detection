"""Create an artificial smoke-test batch with no real customers or labels."""

import numpy as np
import pandas as pd
from fraud import FEATURES

rng = np.random.default_rng(77)
x = pd.DataFrame(rng.normal(0, 0.65, (1000, 28)), columns=FEATURES[:-1])
x["Amount"] = rng.uniform(1, 100, len(x)).round(2)
x.loc[:4, ["V3", "V4", "V7", "V10", "V11", "V12", "V14", "V16", "V17"]] = [
    -9,
    8,
    -8,
    -10,
    8,
    -12,
    -9,
    -8,
    -12,
]
x.to_csv("demo.csv", index=False)
