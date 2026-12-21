"""Batch yield-loss decomposition (Define).

Every component is expressed in percent of the batch size so that they add up
to the batch yield loss ``100 - batch_yield``:

    loss = startup + run_waste + other_tableting + post_tableting

* ``startup``          tablets rejected by the press during start-up
* ``run_waste``        tablets rejected by the press after start-up
* ``other_tableting``  tableting loss not counted by the press reject counter
                       (``100 - tbl_yield`` minus press rejects). This is a
                       residual, not a defect category: it mixes samples,
                       hopper residue, dust and weighing/recording error.
* ``post_tableting``   loss between tableting and the final batch yield
                       (``tbl_yield - batch_yield``, coating and later). Net
                       value; negative in a third of the batches.

Press rejects come from ``total_waste * norm_factor``. That product equals the
batch maximum of the cumulative ``waste`` counter in the time series for every
analysis batch (error < 2e-5). It is the maximum, not the last row: in 298
analysis batches the counter resets to 0 on the last row. It is a raw tablet
count, so it does not depend on the Normalization.csv batch-size typo for
codes 14 and 16.
"""

from __future__ import annotations

import pandas as pd

COMPONENTS = ["startup", "run_waste", "other_tableting", "post_tableting"]
COMPONENT_LABELS = {
    "startup": "시동 폐기",
    "run_waste": "생산 중 폐기",
    "other_tableting": "미계측 타정 손실(잔차)",
    "post_tableting": "타정 후 손실(순값)",
}


def decompose(lab: pd.DataFrame, proc: pd.DataFrame, norm: pd.DataFrame) -> pd.DataFrame:
    """Return one row per batch with the loss components in % of batch size."""
    frame = (
        lab[["batch", "code", "strength_mg", "size", "tbl_yield", "batch_yield"]]
        .merge(proc[["batch", "startup_waste", "total_waste"]], on="batch", validate="one_to_one")
        .merge(norm[["code", "norm_factor"]], on="code", validate="many_to_one")
    )
    press_waste = frame["total_waste"] * frame["norm_factor"]
    size = frame["size"].astype(float)
    out = frame[["batch", "code", "strength_mg", "size"]].copy()
    out["loss"] = 100.0 - frame["batch_yield"]
    out["startup"] = frame["startup_waste"] / size * 100.0
    out["run_waste"] = (press_waste - frame["startup_waste"]) / size * 100.0
    out["other_tableting"] = (100.0 - frame["tbl_yield"]) - press_waste / size * 100.0
    out["post_tableting"] = frame["tbl_yield"] - frame["batch_yield"]
    out["lost_tablets"] = size * out["loss"] / 100.0
    return out


def pareto(components: pd.DataFrame, weight: str = "size") -> pd.DataFrame:
    """Size-weighted share of each component in the total loss, largest first."""
    w = components[weight].astype(float)
    tablets = {c: float((components[c] * w).sum() / 100.0) for c in COMPONENTS}
    table = pd.DataFrame({"component": list(tablets), "lost_tablets": list(tablets.values())})
    table = table.sort_values("lost_tablets", ascending=False).reset_index(drop=True)
    total = table["lost_tablets"].sum()
    table["share"] = table["lost_tablets"] / total
    table["cum_share"] = table["share"].cumsum()
    table["label"] = table["component"].map(COMPONENT_LABELS)
    return table
