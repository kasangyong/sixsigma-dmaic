"""Raw loaders, the batch/campaign table and the holdout guard.

Every loader that returns outcome-bearing data takes a ``period`` argument.
``period="holdout"`` raises unless the unlock file exists (design section 4),
so the holdout cannot be read by accident while the analysis is running.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable, Iterator
from typing import Literal

import pandas as pd

from dmaic import config

Period = Literal["analysis", "holdout", "all"]

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "maj": 5, "jun": 6,
    "jul": 7, "avg": 8, "sep": 9, "okt": 10, "nov": 11, "dec": 12,
}  # fmt: skip

# Columns read as text in the raw file because of blank strings.
_BLANK_NUMERIC = ["api_water", "api_total_impurities", "api_l_impurity", "api_ps01", "api_ps05", "api_ps09"]

# Final-quality columns duplicated into Process.csv; never used as X (design section 2).
PROCESS_OUTCOME_COLUMNS = [
    "Drug release average (%)",
    "Drug release min (%)",
    "Residual solvent",
    "Total impurities",
    "Impurity O",
    "Impurity L",
]


class HoldoutLockedError(RuntimeError):
    """Raised when holdout data is requested before the unlock file exists."""


def _check_period(period: Period) -> None:
    if period in ("holdout", "all") and not config.HOLDOUT_UNLOCK.exists():
        raise HoldoutLockedError(
            f"holdout is locked until {config.HOLDOUT_UNLOCK} exists (design section 4 and 6)"
        )


def start_to_ym(value: str) -> int:
    """Convert the lab ``start`` label (e.g. 'maj.19') to an int yyyymm."""
    month, year = value.strip().split(".")
    return (2000 + int(year)) * 100 + _MONTHS[month]


def strength_to_mg(value: str) -> int:
    """'5MG' / '10M' / '20M' / '40M' -> 5 / 10 / 20 / 40."""
    return int("".join(ch for ch in value if ch.isdigit()))


def read_laboratory_raw() -> pd.DataFrame:
    lab = pd.read_csv(config.RAW / "Laboratory.csv", sep=";")
    for col in _BLANK_NUMERIC:
        lab[col] = pd.to_numeric(lab[col].astype(str).str.strip().replace("", None), errors="coerce")
    lab["strength_mg"] = lab["strength"].map(strength_to_mg)
    lab["start_ym"] = lab["start"].map(start_to_ym)
    return lab


def read_process_raw() -> pd.DataFrame:
    return pd.read_csv(config.RAW / "Process.csv", sep=";")


def read_normalization() -> pd.DataFrame:
    norm = pd.read_csv(config.RAW / "Normalization.csv", sep=";")
    norm.columns = ["code", "batch_size", "norm_factor"]
    return norm


def _timeseries_members() -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(config.RAW / "Process.zip") as zf:
        return [i for i in zf.infolist() if i.filename.endswith(".csv")]


def _parse_timestamp(raw: pd.Series) -> pd.Series:
    text = raw.astype(str).str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    dmy = pd.to_datetime(text, format="%d%m%Y %H:%M", errors="coerce")
    return iso.fillna(dmy)


def read_timeseries_file(member: str, usecols: list[str] | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(config.RAW / "Process.zip") as zf, zf.open(member) as fh:
        frame = pd.read_csv(fh, sep=";", usecols=usecols)
    if "timestamp" in frame.columns:
        frame["timestamp_raw"] = frame["timestamp"].astype(str)
        frame["timestamp"] = _parse_timestamp(frame["timestamp"])
    return frame


def batch_table() -> pd.DataFrame:
    """Batch -> code, campaign id, strength, start month and period.

    Uses only identifiers and dates, never outcomes, so it is safe to build
    for all batches. Cached in data/interim.
    """
    cache = config.INTERIM / "batch_table.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    parts = [
        read_timeseries_file(m.filename, usecols=["campaign", "batch", "code"]).drop_duplicates()
        for m in _timeseries_members()
    ]
    camp = pd.concat(parts, ignore_index=True)
    lab = read_laboratory_raw()[["batch", "code", "strength_mg", "size", "start_ym", "api_batch"]]
    table = lab.merge(camp, on=["batch", "code"], how="left", validate="one_to_one")
    if table["campaign"].isna().any():
        raise ValueError("some batches have no campaign in the time series")
    table["campaign_id"] = table["code"].astype(str) + "-" + table["campaign"].astype(int).astype(str)
    first = table.groupby("campaign_id")["start_ym"].transform("min")
    table["period"] = (first >= config.HOLDOUT_FROM_YM).map({True: "holdout", False: "analysis"})
    table = table.sort_values("batch").reset_index(drop=True)
    # position of the batch inside its campaign (1 = first), ordered by batch number
    table["campaign_pos"] = table.groupby("campaign_id").cumcount() + 1
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    return table


def batches(period: Period) -> pd.Index:
    _check_period(period)
    table = batch_table()
    if period == "all":
        return pd.Index(table["batch"])
    return pd.Index(table.loc[table["period"] == period, "batch"])


def laboratory(period: Period = "analysis") -> pd.DataFrame:
    keep = batches(period)
    lab = read_laboratory_raw()
    return lab[lab["batch"].isin(keep)].reset_index(drop=True)


def process_summary(period: Period = "analysis") -> pd.DataFrame:
    keep = batches(period)
    proc = read_process_raw()
    return proc[proc["batch"].isin(keep)].reset_index(drop=True)


def timeseries(period: Period = "analysis", codes: Iterable[int] | None = None) -> Iterator[pd.DataFrame]:
    """Yield one frame per product-code file, filtered to the period's batches."""
    keep = set(batches(period))
    wanted = None if codes is None else {f"{c}.csv" for c in codes}
    for member in _timeseries_members():
        name = member.filename.split("/")[-1]
        if wanted is not None and name not in wanted:
            continue
        frame = read_timeseries_file(member.filename)
        frame = frame[frame["batch"].isin(keep)]
        if not frame.empty:
            frame["source_file"] = name
            yield frame.reset_index(drop=True)
