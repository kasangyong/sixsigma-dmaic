"""Holdout, exploratory (not pre-registered; labelled "not validated" in the report).

E1  size-standardised loss, holdout vs analysis (Measure weights), by strength
E2  rule compliance and first-batch share, holdout vs analysis
E3  first-batch effect in the holdout (the cause confirmed in Analyze), campaign-clustered CI
E4  secondary rules without the log(size) term (one batch size per strength in the holdout made the
    pre-registered design rank deficient)
E5  the campaigns that did not follow the main rule
E6  mean loss at the same batch size, holdout vs analysis
E7  post hoc: the pre-registered estimators with a minimum-norm solve instead of the full-rank guard
    (main rule point estimate; secondary rules with the pre-registered bootstrap p). Does not replace the verdicts
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_holdout as rh  # noqa: E402

from dmaic import config, improve  # noqa: E402

TABLET_SHARE = {5: 0.199, 10: 0.379, 20: 0.325, 40: 0.097}  # analysis-period tablet share (Measure 8)


def std_loss(d: pd.DataFrame) -> tuple[float, dict[int, float]]:
    m = {int(s): float(np.average(g["loss"], weights=g["size"])) for s, g in d.groupby("strength_mg")}
    return sum(TABLET_SHARE[s] * m[s] for s in TABLET_SHARE), m


def clustered(formula: str, d: pd.DataFrame, term: str) -> dict[str, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.ols(formula, d).fit(cov_type="cluster",
                                    cov_kwds={"groups": d["campaign_id"].astype("category").cat.codes})
    ci = m.conf_int().loc[term]
    return {"effect": round(float(m.params[term]), 3), "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
            "p": round(float(m.pvalues[term]), 4), "batches": int(m.nobs)}


def main() -> None:
    a, h = rh.load_analysis(), rh.load_holdout()
    res: dict[str, object] = {"label": "exploratory, not pre-registered"}
    sa, ma = std_loss(a)
    sh, mh = std_loss(h)
    res["E1_standardised_loss"] = {"analysis": round(sa, 3), "holdout": round(sh, 3), "goal": 1.48,
                                   "by_strength_analysis": {s: round(v, 3) for s, v in ma.items()},
                                   "by_strength_holdout": {s: round(v, 3) for s, v in mh.items()},
                                   "holdout_without_5mg_reweighted": round(
                                       sum(TABLET_SHARE[s] * mh[s] for s in (10, 20, 40))
                                       / sum(TABLET_SHARE[s] for s in (10, 20, 40)), 3),
                                   "analysis_without_5mg_reweighted": round(
                                       sum(TABLET_SHARE[s] * ma[s] for s in (10, 20, 40))
                                       / sum(TABLET_SHARE[s] for s in (10, 20, 40)), 3)}
    res["E2_compliance"] = {
        n: {"batch_share_in_campaigns_ge3": round(float((d["campaign_len"] >= improve.MIN_LEN).mean()), 3),
            "mean_campaign_len": round(float(d.groupby("campaign_id").size().mean()), 2),
            "first_batch_share": round(float(d["first"].mean()), 3)}
        for n, d in (("analysis", a), ("holdout", h))}
    res["E3_first_batch_effect"] = {"holdout": clustered("loss ~ first + C(strength_mg)", h, "first"),
                                    "analysis_same_model": clustered("loss ~ first + C(strength_mg)", a, "first")}
    thr = json.loads((config.REPORTS / "improve" / "improve_results.json").read_text(encoding="utf-8"))
    cyl = {int(k): v for k, v in thr["I4_thresholds"]["cyl_height_median_by_code"].items()}
    rules = {"R2a": (h["lactose_sieve0045"] <= rh.LAC_LIMIT).where(h["lactose_sieve0045"].notna()),
             "R2b": (h["cyl_height_mean"] >= h["code"].map(cyl)).where(h["cyl_height_mean"].notna()
                                                                      & h["code"].isin(cyl))}
    e4 = {}
    for name, ok in rules.items():
        d = h.assign(comply=improve.comply_by_majority(h, ok)).dropna(subset=["comply"])
        e4[name] = clustered("loss ~ comply + C(strength_mg) + first", d, "comply")
    res["E4_secondary_without_log_size"] = e4

    def pinv_effect(d: pd.DataFrame, with_first: bool = False) -> float:
        X, y = improve._design(d, "comply", with_first)
        return float(np.linalg.lstsq(X, y, rcond=None)[0][1])

    hc = h.assign(comply=improve.comply_campaign_length(h))
    main = hc[~hc["campaign_id"].isin(rh.truncated_ids(hc))]
    e7: dict[str, object] = {"main_rule_point_only": round(pinv_effect(main), 3)}
    for name, ok in rules.items():
        d = h.assign(comply=improve.comply_by_majority(h, ok)).dropna(subset=["comply"])
        b = improve.campaign_bootstrap(d, lambda x: pinv_effect(x, True), config.N_BOOT, config.SEED)
        e7[name] = {"effect": round(pinv_effect(d, True), 3),
                    "p_two_sided_boot": round(float(2 * min((b >= 0).mean(), (b <= 0).mean())), 3)}
    res["E7_post_hoc_min_norm"] = e7
    res["holdout_batch_sizes_by_strength"] = {int(s): sorted(int(x) for x in g["size"].unique())
                                              for s, g in h.groupby("strength_mg")}
    same = {int(sz): {"analysis": round(float(a.loc[(a["strength_mg"] == st) & (a["size"] == sz), "loss"].mean()), 3),
                      "holdout": round(float(g["loss"].mean()), 3), "holdout_batches": len(g),
                      "holdout_campaigns": int(g["campaign_id"].nunique())}
            for (st, sz), g in h.groupby(["strength_mg", "size"])}
    res["E6_same_batch_size_mean_loss"] = {f"{st}mg": v for st, v in zip(sorted(h["strength_mg"].unique()),
                                                                          same.values(), strict=True)}
    h = h.assign(comply=improve.comply_campaign_length(h))
    res["E5_not_complying"] = h.loc[h["comply"] == 0, ["batch", "campaign_id", "strength_mg", "campaign_len",
                                                      "loss", "start_ym"]].round(3).to_dict(orient="records")
    (config.REPORTS / "holdout" / "holdout_exploratory.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
