import pytest

from dmaic import config, io

needs_data = pytest.mark.skipif(
    not (config.RAW / "Laboratory.csv").exists(), reason="raw data not downloaded"
)


def test_start_to_ym() -> None:
    assert io.start_to_ym("nov.18") == 201811
    assert io.start_to_ym("maj.19") == 201905
    assert io.start_to_ym("avg.20") == 202008


def test_strength_to_mg() -> None:
    assert [io.strength_to_mg(s) for s in ("5MG", "10M", "20M", "40M")] == [5, 10, 20, 40]


def test_holdout_is_locked() -> None:
    if config.HOLDOUT_UNLOCK.exists():
        pytest.skip("holdout already unlocked")
    with pytest.raises(io.HoldoutLockedError):
        io.laboratory("holdout")
    with pytest.raises(io.HoldoutLockedError):
        io.laboratory("all")


@needs_data
def test_split_matches_design() -> None:
    table = io.batch_table()
    assert len(table) == 1005
    assert table["campaign_id"].nunique() == 187
    counts = table.groupby("period").agg(batches=("batch", "size"), campaigns=("campaign_id", "nunique"))
    assert counts.loc["analysis"].tolist() == [621, 129]
    assert counts.loc["holdout"].tolist() == [384, 58]
    # no campaign crosses the boundary
    assert (table.groupby("campaign_id")["period"].nunique() == 1).all()


@needs_data
def test_analysis_loaders_exclude_holdout() -> None:
    lab = io.laboratory("analysis")
    proc = io.process_summary("analysis")
    holdout_ids = set(io.batch_table().query("period == 'holdout'")["batch"])
    assert len(lab) == 621 and len(proc) == 621
    assert holdout_ids.isdisjoint(lab["batch"]) and holdout_ids.isdisjoint(proc["batch"])
