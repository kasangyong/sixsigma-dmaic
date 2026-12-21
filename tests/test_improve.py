import numpy as np
import pandas as pd

from dmaic import improve


def _frame() -> pd.DataFrame:
    # campaign A: 1 batch, B: 2 batches, C: 4 batches; strengths 5 and 10
    rows = []
    for cid, n, s in [("A", 1, 5), ("B", 2, 10), ("C", 4, 5), ("D", 3, 10)]:
        for k in range(n):
            rows.append({"campaign_id": cid, "batch": len(rows) + 1, "campaign_pos": k + 1, "strength_mg": s,
                         "size": 1_000_000 * (1 + len(rows) % 2)})
    f = pd.DataFrame(rows)
    f["loss"] = 1.0 + 1.0 * (f["campaign_pos"] == 1)
    return f


def test_comply_campaign_length() -> None:
    f = _frame()
    c = improve.comply_campaign_length(f)
    assert c.groupby(f["campaign_id"]).first().to_dict() == {"A": 0, "B": 0, "C": 1, "D": 1}


def test_h2_effect_recovers_dilution_without_first() -> None:
    f = _frame()
    f["comply"] = improve.comply_campaign_length(f)
    # short campaigns: losses 2 | 2,1 ; long: 2,1,1,1 | 2,1,1  -> long campaigns have lower mean loss
    assert improve.h2_effect(f) < 0
    # with the first-batch covariate the effect disappears exactly (loss depends on first only)
    assert abs(improve.h2_effect(f, with_first=True)) < 1e-9


def test_h2_effect_returns_nan_when_contrast_vanishes() -> None:
    f = _frame()
    f["comply"] = 1  # no contrast: a resample can end up like this
    assert np.isnan(improve.h2_effect(f))


def test_comply_by_majority_drops_ties() -> None:
    f = pd.DataFrame({"campaign_id": ["A", "A", "B", "B", "C"], "x": [1, 0, 1, 1, np.nan]})
    ok = (f["x"] == 1).where(f["x"].notna())
    out = improve.comply_by_majority(f, ok)
    assert np.isnan(out.iloc[0]) and out.iloc[2] == 1.0 and np.isnan(out.iloc[4])


def test_campaign_bootstrap_is_reproducible_and_keeps_campaigns_whole() -> None:
    f = _frame()
    sizes: list[int] = []

    def stat(d: pd.DataFrame) -> float:
        sizes.append(len(d))
        return float(d["loss"].mean())

    a = improve.campaign_bootstrap(f, stat, n_boot=20, seed=1)
    b = improve.campaign_bootstrap(f, stat, n_boot=20, seed=1)
    assert np.array_equal(a, b)
    # strength 5 has campaigns of 1 and 4 batches, strength 10 of 2 and 3: totals are sums of whole campaigns
    possible5 = {2, 5, 8}
    possible10 = {4, 5, 6}
    assert all(any(n - x in possible10 for x in possible5) for n in sizes)


def test_merge_plan_respects_gap_and_max_len() -> None:
    camps = pd.DataFrame({
        "campaign_id": ["a", "b", "c", "d"], "code": [1, 1, 1, 2], "strength_mg": [5, 5, 5, 10],
        "size": [1, 1, 1, 1], "n": [1, 2, 5, 1], "m0": [0, 1, 10, 0], "m1": [0, 1, 10, 0], "order": [0, 1, 2, 3],
    })
    plan = improve.merge_plan(camps, max_gap_months=2, max_len={5: 17, 10: 17})
    assert plan["removed"].tolist() == ["b"]  # c is 9 months after b; d has no neighbour
    assert improve.merge_plan(camps, max_gap_months=2, max_len={5: 2, 10: 2}).empty


def test_merge_plan_measures_pull_forward_from_head_end() -> None:
    # a ends month 0; b starts month 2, c starts month 4. Chained: c would be pulled forward 4 months from a's end
    camps = pd.DataFrame({
        "campaign_id": ["a", "b", "c"], "code": [1, 1, 1], "strength_mg": [5, 5, 5], "size": [1, 1, 1],
        "n": [1, 1, 1], "m0": [0, 2, 4], "m1": [0, 2, 4], "order": [0, 1, 2],
    })
    plan = improve.merge_plan(camps, max_gap_months=3, max_len={5: 17})
    assert plan["removed"].tolist() == ["b"]
    assert plan["pull_forward"].max() <= 3


def test_h2_judge_guards() -> None:
    f = _frame()
    f["comply"] = improve.comply_campaign_length(f)
    out = improve.h2_judge(f, min_campaigns=8)
    assert out["status"] == "not_judgeable"
    f["comply"] = 1
    assert improve.h2_judge(f, min_campaigns=1)["status"] == "not_judgeable"


def test_implicit_weights_sum_to_one_and_reproduce_coefficient() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for s in (5, 10):
        for c in range(12):
            n = int(rng.integers(1, 6))
            for k in range(n):
                rows.append({"campaign_id": f"{s}-{c}", "batch": len(rows), "campaign_pos": k + 1, "strength_mg": s,
                             "size": 1_000_000 * (1 + (c % 3))})
    f = pd.DataFrame(rows)
    f["comply"] = improve.comply_campaign_length(f)
    delta = {5: -2.0, 10: -0.5}
    f["loss"] = 1.0 + f["strength_mg"].map(delta) * f["comply"]
    w = improve.implicit_strength_weights(f)
    assert abs(sum(w.values()) - 1) < 1e-9
    assert abs(improve.h2_effect(f) - sum(delta[s] * w[s] for s in w)) < 1e-9


def test_factorial_power_monotone_and_bounded() -> None:
    p1 = improve.factorial_power(0.3, 1.0, 16, 5)
    p2 = improve.factorial_power(1.0, 1.0, 16, 5)
    p3 = improve.factorial_power(1.0, 1.0, 64, 53)
    assert 0.05 <= p1 < p2 < p3 <= 1.0
    assert abs(improve.factorial_power(0.0, 1.0, 16, 5) - 0.05) < 1e-6
