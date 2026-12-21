"""Data cleaning rules (Measure). Every rule is applied with the same code to any period.

Rules (docs/phases/measure.md section 2):
* hardness value 0 -> missing
* averages of hardness are not used (role 'excluded' in variables.py)
* batch_yield > 100 and negative residual tableting loss are flagged, not dropped;
  the analysis is repeated without flagged batches as a sensitivity check
* time-series timestamps are not trusted across files (mixed formats, swapped
  day/month); elapsed time inside a batch is row order x 10 s
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

SAMPLE_SECONDS = 10

_ZERO_IS_MISSING = ["tbl_min_hardness", "tbl_max_hardness", "fct_min_hardness", "fct_max_hardness"]


def laboratory(lab: pd.DataFrame) -> pd.DataFrame:
    out = lab.copy()
    for col in _ZERO_IS_MISSING:
        out.loc[out[col] == 0, col] = np.nan
    out["flag_yield_gt100"] = out["batch_yield"] > 100
    return out


def process(proc: pd.DataFrame) -> pd.DataFrame:
    out = proc.copy()
    out["weekend"] = out["weekend"].map({"yes": 1, "no": 0}).astype(float)
    return out


def batch_frame(lab: pd.DataFrame, proc: pd.DataFrame, components: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """One analysis row per batch: cleaned lab + process + loss components + batch table."""
    lab_c = laboratory(lab)
    proc_c = process(proc)
    frame = (
        lab_c.merge(proc_c.drop(columns=["code"]), on="batch", validate="one_to_one")
        .merge(
            components[["batch", "loss", "startup", "run_waste", "other_tableting", "post_tableting", "lost_tablets"]],
            on="batch",
            validate="one_to_one",
        )
        .merge(table[["batch", "campaign_id", "campaign_pos", "period"]], on="batch", validate="one_to_one")
    )
    frame["flag_other_negative"] = frame["other_tableting"] < 0
    frame["flag_any"] = frame["flag_yield_gt100"] | frame["flag_other_negative"]
    return frame.sort_values("batch").reset_index(drop=True)


def elapsed_seconds(ts: pd.DataFrame) -> pd.Series:
    """Elapsed time inside each batch from row order, ignoring the unreliable timestamps."""
    return ts.groupby("batch").cumcount() * SAMPLE_SECONDS


COUNTER_MISMATCH_PP = 5.0


def counter_yield(timeseries: Iterable[pd.DataFrame], frame: pd.DataFrame) -> pd.DataFrame:
    """Recorded tableting yield against the press counter (produced is counted in thousands).

    ``ts_incomplete``: the counter is more than COUNTER_MISMATCH_PP below the recorded
    yield, so the time series (and the press reject count derived from it) is missing
    rows. ``counter_mismatch``: the two differ by more than COUNTER_MISMATCH_PP either way.
    """
    rows = [ts.groupby("batch").agg(produced_k=("produced", "max"), waste_max=("waste", "max")) for ts in timeseries]
    cnt = pd.concat(rows).reset_index().merge(frame[["batch", "size", "tbl_yield", "strength_mg"]], on="batch")
    cnt["counter_yield"] = cnt["produced_k"] * 1000 / cnt["size"] * 100
    cnt["diff"] = cnt["tbl_yield"] - cnt["counter_yield"]
    cnt["resolution_pp"] = 1000 / cnt["size"] * 100
    cnt["ts_incomplete"] = cnt["diff"] > COUNTER_MISMATCH_PP
    cnt["counter_mismatch"] = cnt["diff"].abs() > COUNTER_MISMATCH_PP
    return cnt
