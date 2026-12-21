"""Control helpers: residual control charts with analysis-period limits, and their performance by simulation.

Charts (design section C, Control):

* A  batch chart: I chart (3 sigma) of the log-loss residual after the strength x first-batch mean.
* B  EWMA of the same standardised residual, limit L calibrated per strength by simulation (in-control ARL
     about 370 batches).
* C  campaign chart: campaign mean residual, limit 3 * sqrt(tau^2 + sigma_w^2 / n) from variance components.
* D  start-up chart: I chart (3 sigma) of the log start-up waste residual (same centring as A).

Batches of one campaign share material and start-up, so they are correlated. The batch charts therefore use the
plain standard deviation of the residuals, not the moving range (which would understate sigma, Measure 6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter

LOG_FLOOR = 0.05  # % (same as Measure) before the log transform
LAMBDA = 0.2  # EWMA weight
K_SIGMA = 3.0


@dataclass(frozen=True)
class ChartLimits:
    """Per-strength centring and spread, all estimated on the analysis period."""

    center: dict[tuple[int, int], float]  # (strength, first) -> mean log value
    sigma: dict[int, float]  # strength -> SD of residuals
    tau2: dict[int, float]  # strength -> between-campaign variance of residuals (chart C only)
    sigma_w2: dict[int, float]  # strength -> within-campaign variance of residuals (chart C only)


def log_value(x: pd.Series) -> pd.Series:
    return np.log(x.clip(lower=LOG_FLOOR))


def fit_limits(f: pd.DataFrame, col: str = "loss") -> ChartLimits:
    y = log_value(f[col])
    sv, kv, yv = f["strength_mg"].to_numpy(int), f["first"].to_numpy(int), y.to_numpy(float)
    center = {(int(s), int(k)): float(yv[(sv == s) & (kv == k)].mean())
              for s in np.unique(sv) for k in np.unique(kv[sv == s])}
    r = residuals(f, col, center)
    sigma, tau2, sigma_w2 = {}, {}, {}
    for s in sorted(f["strength_mg"].unique()):
        m = (f["strength_mg"] == s).to_numpy()
        rs, cs = r[m], f.loc[m, "campaign_id"]
        sigma[int(s)] = float(rs.std(ddof=1))
        g = rs.groupby(cs)
        n = g.size()
        within = float(((rs - g.transform("mean")) ** 2).sum() / max(len(rs) - len(n), 1))
        between = float(g.mean().var(ddof=1) - (within / n).mean())
        sigma_w2[int(s)], tau2[int(s)] = within, max(between, 0.0)
    return ChartLimits(center, sigma, tau2, sigma_w2)


def residuals(f: pd.DataFrame, col: str, center: dict[tuple[int, int], float]) -> pd.Series:
    keys = zip(f["strength_mg"].astype(int), f["first"].astype(int), strict=True)
    return log_value(f[col]) - np.array([center[k] for k in keys])


def ewma(z: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """EWMA started at 0 (the in-control mean of a standardised residual)."""
    out: np.ndarray = lfilter([lam], [1.0, -(1.0 - lam)], z)
    return out


def ewma_limit(L: float, lam: float = LAMBDA) -> float:
    return L * float(np.sqrt(lam / (2.0 - lam)))


def chart_flags(
    z: np.ndarray, run: np.ndarray, s: int, lim: ChartLimits, ewma_L: float | dict[int, float],
    zs: np.ndarray | None = None, ok: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Signals of charts A-D for one strength's batches in production order.

    ``z`` is the standardised log-loss residual, ``run`` a campaign label that is constant within a campaign and
    changes between campaigns (0, 0, 1, 1, 1, 2, ...). Chart C flags the last batch of a campaign, because the
    campaign mean is known only then. ``zs`` and ``ok`` (standardised start-up residual, usable flag) add chart D.
    """
    L = ewma_L[s] if isinstance(ewma_L, dict) else ewma_L
    out = {"A": np.abs(z) > K_SIGMA, "B": np.abs(ewma(z)) > ewma_limit(L)}
    _, inv, n = np.unique(run, return_inverse=True, return_counts=True)
    mean_r = np.bincount(inv, weights=z * lim.sigma[s]) / n
    half = K_SIGMA * np.sqrt(lim.tau2[s] + lim.sigma_w2[s] / n)
    is_last = np.r_[run[1:] != run[:-1], True]
    out["C"] = is_last & (np.abs(mean_r) > half)[inv]
    if zs is not None and ok is not None:
        out["D"] = ok & (np.abs(zs) > K_SIGMA)
    out["any"] = np.logical_or.reduce([v for v in out.values()])
    return out


def signals(
    seq: pd.DataFrame, lim: ChartLimits, ewma_L: float | dict[int, float], startup_lim: ChartLimits | None = None
) -> pd.DataFrame:
    """DataFrame form of ``chart_flags`` for one strength's batches in production order (campaigns contiguous)."""
    s = int(seq["strength_mg"].iloc[0])
    z = (residuals(seq, "loss", lim.center) / lim.sigma[s]).to_numpy()
    cid = seq["campaign_id"]
    run = (cid != cid.shift()).cumsum().to_numpy()
    zs = ok = None
    if startup_lim is not None:
        zs = (residuals(seq, "startup", startup_lim.center) / startup_lim.sigma[s]).to_numpy()
        ok = ~seq["ts_incomplete"].astype(bool).to_numpy()
    return pd.DataFrame(chart_flags(z, run, s, lim, ewma_L, zs, ok), index=seq.index)


def campaign_pool(f: pd.DataFrame) -> dict[int, list[pd.DataFrame]]:
    """Campaigns of each strength, each as its own frame in production order."""
    pool: dict[int, list[pd.DataFrame]] = {}
    for s in sorted(f["strength_mg"].unique()):
        g = f[f["strength_mg"] == s]
        pool[int(s)] = [c.sort_values("batch") for _, c in g.groupby("campaign_id", sort=False)]
    return pool


def draw_sequence(pool: list[pd.DataFrame], n_campaigns: int, rng: np.random.Generator) -> pd.DataFrame:
    idx = rng.integers(0, len(pool), size=n_campaigns)
    return pd.concat([pool[i] for i in idx], ignore_index=True)


def run_lengths_z(z_seqs: list[np.ndarray], L: float) -> np.ndarray:
    """Batches until the first EWMA signal (zero state) in each sequence; NaN when there is none."""
    h = ewma_limit(L)
    out = np.full(len(z_seqs), np.nan)
    for i, z in enumerate(z_seqs):
        hit = np.flatnonzero(np.abs(ewma(z)) > h)
        if hit.size:
            out[i] = hit[0] + 1
    return out


def calibrate_ewma_L(z_seqs: list[np.ndarray], target_arl: float = 370.0, lo: float = 2.0, hi: float = 5.0) -> float:
    """Smallest L whose in-control ARL reaches ``target_arl``.

    Each sequence must be much longer than the target, so that censoring is rare. Censored runs count as their
    full length (a conservative lower bound on the ARL).
    """
    lens = np.array([len(z) for z in z_seqs], dtype=float)

    def arl(L: float) -> float:
        rl = run_lengths_z(z_seqs, L)
        return float(np.where(np.isnan(rl), lens, rl).mean())

    for _ in range(30):
        mid = (lo + hi) / 2
        if arl(mid) < target_arl:
            lo = mid
        else:
            hi = mid
    return hi


def detection_delay(flag: np.ndarray, start: int) -> float:
    """Batches from the shift start to the first signal at or after it (1 = caught on the first shifted batch).

    Signals before ``start`` are ignored (steady state: the chart keeps running after a false alarm). Returns inf
    when nothing is flagged after ``start``.
    """
    hit = np.flatnonzero(flag[start:])
    return float(hit[0] + 1) if hit.size else float("inf")
