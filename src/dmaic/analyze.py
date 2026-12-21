"""Analyze helpers: campaign summaries, rule screen, grouped cross-validation."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests


def add_features(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy()
    out["log_size"] = np.log(out["size"].astype(float))
    out["first"] = (out["campaign_pos"] == 1).astype(int)
    out["startup_tablets"] = out["startup"] * out["size"] / 100
    out["pos_c"] = out["campaign_pos"].clip(upper=6).astype(int).astype(str)
    out["campaign_len"] = out.groupby("campaign_id")["batch"].transform("size")
    return out


def campaigns(f: pd.DataFrame) -> pd.DataFrame:
    c = (
        f.groupby("campaign_id")
        .agg(
            n=("batch", "size"),
            code=("code", "first"),
            strength_mg=("strength_mg", "first"),
            size=("size", "first"),
            start_ym=("start_ym", "min"),
            lost=("lost_tablets", "sum"),
            tablets=("size", "sum"),
            mean_loss=("loss", "mean"),
        )
        .reset_index()
    )
    c["wloss"] = c["lost"] / c["tablets"] * 100
    c["log_size"] = np.log(c["size"].astype(float))
    return c


def rule_screen(f: pd.DataFrame, candidates: list[str], y: str = "loss") -> pd.DataFrame:
    """Each controllable X alone, adjusted for first batch, batch size and product code,
    campaign-clustered standard errors, Holm correction over the family."""
    rows = []
    for c in candidates:
        d = f[[c, y, "first", "log_size", "code", "campaign_id"]].dropna().copy()
        if d[c].std() == 0:
            continue
        d["xz"] = (d[c] - d[c].mean()) / d[c].std()
        groups = d["campaign_id"].astype("category").cat.codes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.ols(f"{y} ~ xz + first + log_size + C(code)", d).fit(
                cov_type="cluster", cov_kwds={"groups": groups}
            )
        rows.append({"x": c, "coef_per_sd": m.params["xz"], "se": m.bse["xz"], "p": m.pvalues["xz"], "n": len(d)})
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


class Regressor(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> object: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


def grouped_cv_mae(
    model_factory: Callable[[], Regressor], X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5
) -> tuple[float, float]:
    """Mean and sd of MAE over GroupKFold folds (groups = campaigns)."""
    maes = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = model_factory()
        model.fit(X.iloc[tr], y.iloc[tr])
        maes.append(float(np.mean(np.abs(model.predict(X.iloc[te]) - y.iloc[te]))))
    return float(np.mean(maes)), float(np.std(maes))
