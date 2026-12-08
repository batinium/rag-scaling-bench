"""
log-log slope (+/- 95% ci)
python bench/fit.py results/retrieval_flat_varyN.csv N
"""
import sys

import numpy as np
import pandas as pd


def slope(x, y):
    lx, ly = np.log(x), np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    (m, c), res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    n = len(lx)
    if n > 2:
        s2 = res[0] / (n - 2)
        se = np.sqrt(s2 / ((lx - lx.mean()) ** 2).sum())
    else:
        se = float("nan")
    return m, 1.96 * se


if __name__ == "__main__":
    path, var = sys.argv[1], sys.argv[2]
    df = pd.read_csv(path)
    m, ci = slope(df[var].values, df["per_query_s"].values)
    print(f"{path}: slope vs {var} = {m:.3f} +/- {ci:.3f}")
