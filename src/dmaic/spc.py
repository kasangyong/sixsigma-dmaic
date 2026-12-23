"""Control-chart and capability helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

D2_N2 = 1.128  # d2 for moving range of 2
D4_N2 = 3.267


@dataclass(frozen=True)
class IMRLimits:
    center: float
    sigma: float
    lcl: float
    ucl: float
    mr_bar: float
    mr_ucl: float


def imr_limits(x: pd.Series | np.ndarray) -> IMRLimits:
    values = np.asarray(x, dtype=float)
    mr = np.abs(np.diff(values))
    mr_bar = float(mr.mean())
    sigma = mr_bar / D2_N2
    center = float(values.mean())
    return IMRLimits(center, sigma, center - 3 * sigma, center + 3 * sigma, mr_bar, D4_N2 * mr_bar)


def western_electric(x: pd.Series | np.ndarray, lim: IMRLimits) -> pd.DataFrame:
    """Rules 1 (beyond 3 sigma), 2 (9 in a row on one side), 3 (6 in a row trending)."""
    values = np.asarray(x, dtype=float)
    n = len(values)
    r1 = (values > lim.ucl) | (values < lim.lcl)
    side = np.sign(values - lim.center)
    r2 = np.zeros(n, dtype=bool)
    for i in range(8, n):
        window = side[i - 8 : i + 1]
        if abs(window.sum()) == 9:
            r2[i] = True
    diff = np.sign(np.diff(values))
    r3 = np.zeros(n, dtype=bool)
    for i in range(5, n):
        window = diff[i - 5 : i]
        if abs(window.sum()) == 5:
            r3[i] = True
    return pd.DataFrame({"rule1": r1, "rule2": r2, "rule3": r3})


@dataclass(frozen=True)
class Capability:
    n: int
    mean: float
    sd: float
    lsl: float
    ppl_normal: float
    frac_below_observed: float
    frac_below_normal: float


def ppl(x: pd.Series | np.ndarray, lsl: float) -> Capability:
    """One-sided lower capability under normality, plus the observed fraction below the limit.

    A percentile-based index is not reported: with n < 740 the 0.135th percentile is
    just the sample minimum, so the index would be noise."""
    values = np.asarray(x, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    return Capability(
        n=len(values),
        mean=mean,
        sd=sd,
        lsl=lsl,
        ppl_normal=(mean - lsl) / (3 * sd),
        frac_below_observed=float((values < lsl).mean()),
        frac_below_normal=float(stats.norm.cdf(lsl, mean, sd)),
    )


def mean_gain_for_ppl(mean: float, sd: float, lsl: float, target: float) -> float:
    """How far the mean must rise, at the same spread, for the one-sided index to reach ``target``.

    Zero when the index already meets the target."""
    return max(0.0, lsl + 3 * target * sd - mean)
