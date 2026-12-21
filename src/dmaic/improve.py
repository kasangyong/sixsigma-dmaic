"""Improve helpers: the H2 effect estimator, a strength-stratified campaign bootstrap, and the campaign-merge plan.

The same estimator is used on the analysis period (expected effect, H2') and on the holdout (H2), so the two
numbers are comparable by construction.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import nct, t

MIN_LEN = 3  # main rule: a campaign has at least this many batches


def _design(f: pd.DataFrame, rule_col: str, with_first: bool) -> tuple[np.ndarray, np.ndarray]:
    """loss ~ rule + log(size) + strength dummies (+ first batch).

    The main rule (campaign length) must be fitted without ``first``: the first-batch share is the path through
    which campaign length acts (Analyze A2). Secondary rules keep ``first`` as a covariate.
    """
    strengths = sorted(f["strength_mg"].unique())
    cols = [np.ones(len(f)), f[rule_col].to_numpy(float), np.log(f["size"].to_numpy(float))]
    cols += [(f["strength_mg"] == s).to_numpy(float) for s in strengths[1:]]
    if with_first:
        cols.append((f["campaign_pos"] == 1).to_numpy(float))
    return np.column_stack(cols), f["loss"].to_numpy(float)


def h2_effect(f: pd.DataFrame, rule_col: str = "comply", with_first: bool = False) -> float:
    """Batch-level difference in loss (comply - not comply), adjusted for strength and batch size.

    Use ``h2_judge`` for a judgement. This form is for bootstrap replicates: a replicate whose design is rank
    deficient (the contrast vanished) returns NaN, and such replicates are dropped and counted (design section 6).
    """
    X, y = _design(f, rule_col, with_first)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return float("nan")
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1])


MIN_CAMPAIGNS = 8  # design section 6: both groups need at least this many campaigns


def h2_judge(
    f: pd.DataFrame, rule_col: str = "comply", with_first: bool = False, min_campaigns: int = MIN_CAMPAIGNS
) -> dict[str, object]:
    """Guarded H2 estimate. Returns status "not_judgeable" instead of a number when either group has fewer than
    ``min_campaigns`` campaigns, or when the design matrix is rank deficient (for example, compliance identical
    within every strength). Rows with a missing rule value are dropped first; the counts returned are after that."""
    d = f.dropna(subset=[rule_col])
    camp = d.groupby("campaign_id")[rule_col].first()
    n1, n0 = int((camp == 1).sum()), int((camp == 0).sum())
    out: dict[str, object] = {"campaigns_comply": n1, "campaigns_not": n0, "batches": len(d)}
    if n1 < min_campaigns or n0 < min_campaigns:
        return {**out, "status": "not_judgeable", "reason": f"fewer than {min_campaigns} campaigns in a group"}
    X, _ = _design(d, rule_col, with_first)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return {**out, "status": "not_judgeable", "reason": "rank-deficient design"}
    return {**out, "status": "ok", "effect": h2_effect(d, rule_col, with_first)}


def implicit_strength_weights(f: pd.DataFrame, rule_col: str = "comply", with_first: bool = False) -> dict[int, float]:
    """Exact weight the pooled OLS coefficient gives to each strength.

    The coefficient is a'y with a = row of (X'X)^-1 X'. If the true effect is delta_s within strength s, the
    expected coefficient is sum_s delta_s * w_s with w_s = sum over batches of s of a_i * rule_i. The weights sum
    to 1 and depend on X only (no outcome), so they can be computed for the holdout before reading its losses.
    """
    X, _ = _design(f, rule_col, with_first)
    a = np.linalg.pinv(X)[1]
    r = f[rule_col].to_numpy(float)
    strengths = f["strength_mg"].to_numpy(int)
    return {int(s): float((a * r)[strengths == s].sum()) for s in np.unique(strengths)}


def effect_by_strength(f: pd.DataFrame, rule_col: str = "comply") -> dict[int, float]:
    """Within-strength version of the H2 estimator (comply + log size). Strengths without contrast are skipped."""
    out = {}
    for s in sorted(f["strength_mg"].unique()):
        g = f[f["strength_mg"] == s]
        if g[rule_col].nunique() < 2:
            continue
        X = np.column_stack([np.ones(len(g)), g[rule_col].to_numpy(float), np.log(g["size"].to_numpy(float))])
        beta, *_ = np.linalg.lstsq(X, g["loss"].to_numpy(float), rcond=None)
        out[int(s)] = float(beta[1])
    return out


def comply_campaign_length(f: pd.DataFrame, min_len: int = MIN_LEN) -> pd.Series:
    """Main rule. Compliance is a campaign property: every batch of a campaign shares it."""
    n = f.groupby("campaign_id")["batch"].transform("size")
    return (n >= min_len).astype(int)


def comply_by_majority(f: pd.DataFrame, batch_ok: pd.Series) -> pd.Series:
    """Secondary rules. A campaign complies when more than half of its judged batches comply.

    Batches without a value (NaN in ``batch_ok``) are not judged. Campaigns split exactly in half, or with no
    judged batch, get NaN and are left out (design section 6).
    """
    share = batch_ok.astype(float).groupby(f["campaign_id"]).transform("mean")
    out = pd.Series(np.where(share > 0.5, 1.0, np.where(share < 0.5, 0.0, np.nan)), index=f.index)
    return out.where(share.notna())


def campaign_bootstrap(
    f: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    n_boot: int,
    seed: int,
    strata: str = "strength_mg",
) -> np.ndarray:
    """Resample whole campaigns with replacement, within strata, and recompute ``stat``.

    Rows are copied as they are, so ``stat`` must only use columns computed before resampling (for example
    compliance, which is a property of the original campaign).
    """
    rng = np.random.default_rng(seed)
    pos = pd.Series(np.arange(len(f)), index=f.index)
    rows_of = {cid: pos[idx].to_numpy() for cid, idx in f.groupby("campaign_id", sort=False).groups.items()}
    camp_strata = f.groupby("campaign_id", sort=False)[strata].first()
    groups = [camp_strata.index[camp_strata == s].to_numpy() for s in sorted(camp_strata.unique())]
    out = np.empty(n_boot)
    for b in range(n_boot):
        picked = [rows_of[cid] for ids in groups for cid in rng.choice(ids, size=len(ids), replace=True)]
        out[b] = stat(f.iloc[np.concatenate(picked)])
    return out


def month_index(ym: pd.Series) -> pd.Series:
    return (ym // 100) * 12 + ym % 100


def merge_plan(
    camps: pd.DataFrame, max_gap_months: int, max_len: dict[int, int], min_len: int = MIN_LEN
) -> pd.DataFrame:
    """Greedy planning scenario: merge two neighbouring campaigns of the same product code when at least one is
    short, the later one is pulled forward by at most ``max_gap_months`` and the merged campaign stays within
    ``max_len[strength]`` (the longest campaign observed for that strength).

    A merged campaign keeps running from the head campaign's original end month, so the pull-forward of every
    later campaign is measured from that month, also in chained merges.

    ``camps`` needs campaign_id, code, strength_mg, size, n, m0 (first month index), m1 (last month index) and
    order (production order). Returns one row per removed changeover, i.e. per first batch that disappears.
    """
    removed = []
    for _, g in camps.sort_values("order").groupby("code", sort=False):
        rows = g.to_dict("records")
        i = 0
        while i < len(rows) - 1:
            a, b = rows[i], rows[i + 1]
            pull = b["m0"] - a["m1"]  # a["m1"] stays the head's original end month after merges
            cap = max_len[int(a["strength_mg"])]
            if (a["n"] < min_len or b["n"] < min_len) and pull <= max_gap_months and a["n"] + b["n"] <= cap:
                removed.append({"code": a["code"], "strength_mg": a["strength_mg"], "size": b["size"],
                                "merged_into": a["campaign_id"], "removed": b["campaign_id"], "pull_forward": pull})
                rows[i] = {**a, "n": a["n"] + b["n"]}
                del rows[i + 1]
            else:
                i += 1
    return pd.DataFrame(removed, columns=["code", "strength_mg", "size", "merged_into", "removed", "pull_forward"])


def factorial_power(delta: float, sigma: float, n_runs: int, df_error: int, alpha: float = 0.05) -> float:
    """Power of a two-sided t test for one main effect of a two-level factorial with ``n_runs`` runs.

    The effect estimate is mean(high) - mean(low) over n_runs/2 runs each, so its SE is 2 * sigma / sqrt(n_runs).
    """
    ncp = delta / (2 * sigma / np.sqrt(n_runs))
    tc = t.ppf(1 - alpha / 2, df_error)
    return float(1 - nct.cdf(tc, df_error, ncp) + nct.cdf(-tc, df_error, ncp))
