"""Analyze phase on the analysis period only.

A1 loss by campaign position          A6 variance components (code, campaign, API lot)
A2 campaign length (dilution model)   A7 residual (unmetered) loss vs size / first batch
A3 controllable-X screen (Holm)       A8 mean shifts in 20mg / 10mg
A4 weekend mechanism                  A9 impurities vs API lot attributes (secondary Y2)
A5 start-up waste mechanism           A10 H1 prediction model (frozen here)
                                      A11 reverse-causation check for campaign length
                                      A12 in-process variable screen (association, not rules)
"""

from __future__ import annotations

import json
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dmaic import analyze, config, plotting, spc, variables

warnings.filterwarnings("ignore", category=UserWarning)
OUT = config.REPORTS / "analyze"
H1_FEATURES_EXTRA = ["first", "log_size"]


def h1_model() -> HistGradientBoostingRegressor:
    """Frozen H1 model (hyper-parameters fixed before the holdout is opened)."""
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20, random_state=config.SEED
    )


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    res: dict[str, object] = {}

    # ---------------- A1 campaign position ----------------
    a1 = {}
    for y in ["loss", "startup", "run_waste", "other_tableting", "post_tableting"]:
        m = smf.mixedlm(f"{y} ~ first + log_size + C(strength_mg)", f, groups=f["code"]).fit()
        ci = m.conf_int().loc["first"]
        a1[y] = {"first_effect_pp": float(m.params["first"]), "ci95": [float(ci[0]), float(ci[1])],
                 "p": float(m.pvalues["first"])}
    res["A1_first_batch_effect"] = a1
    m_pos = smf.mixedlm("loss ~ C(pos_c) + log_size + C(strength_mg)", f, groups=f["code"]).fit()
    res["A1_position_effects_vs_first"] = {
        k.replace("C(pos_c)[T.", "pos").replace("]", ""): round(float(v), 3)
        for k, v in m_pos.params.items() if "pos_c" in k
    }

    cl_all = f["campaign_id"].astype("category").cat.codes
    m1c = smf.ols("loss ~ first + C(code)", f).fit(cov_type="cluster", cov_kwds={"groups": cl_all})
    res["A1_first_effect_code_fe_campaign_cluster"] = {
        "first_effect_pp": round(float(m1c.params["first"]), 3),
        "ci95": [round(float(v), 3) for v in m1c.conf_int().loc["first"]]}
    f82 = f[f["batch"] != 82]
    m82 = smf.ols("loss ~ first + C(code)", f82).fit(
        cov_type="cluster", cov_kwds={"groups": f82["campaign_id"].astype("category").cat.codes})
    res["A1_sensitivity_without_batch82"] = {
        "model": "code FE, campaign-clustered SE",
        "first_effect_pp": round(float(m82.params["first"]), 3),
        "ci95": [round(float(v), 3) for v in m82.conf_int().loc["first"]]}

    # sensitivity: without flagged and ts-incomplete batches
    clean_f = f[~f["flag_any"] & ~f["ts_incomplete"]]
    ms = smf.mixedlm("loss ~ first + log_size + C(strength_mg)", clean_f, groups=clean_f["code"]).fit()
    res["A1_sensitivity_without_flagged"] = {"n": len(clean_f), "first_effect_pp": float(ms.params["first"]),
                                             "p": float(ms.pvalues["first"])}

    by_s = {}
    for s_mg in config.STRENGTHS_MG:
        g = f[f["strength_mg"] == s_mg]
        mg = smf.ols("loss ~ first + C(code)", g).fit(
            cov_type="cluster", cov_kwds={"groups": g["campaign_id"].astype("category").cat.codes})
        by_s[str(s_mg)] = {"first_effect_pp": round(float(mg.params["first"]), 3),
                           "ci95": [round(float(v), 3) for v in mg.conf_int().loc["first"]],
                           "n": len(g), "campaigns": int(g["campaign_id"].nunique())}
    res["A1_first_batch_effect_by_strength"] = by_s

    pos_tab = f.groupby("pos_c")[["loss", "startup", "other_tableting", "run_waste", "post_tableting"]].mean()
    pos_tab["n"] = f.groupby("pos_c").size()
    pos_tab.to_csv(OUT / "loss_by_campaign_position.csv")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    comps = ["startup", "run_waste", "other_tableting", "post_tableting"]
    labels = {"startup": "시동 폐기", "run_waste": "생산 중 폐기", "other_tableting": "미계측 손실(잔차)",
              "post_tableting": "타정 후(순값)"}
    x = np.arange(len(pos_tab))
    bottom_pos = np.zeros(len(pos_tab))
    bottom_neg = np.zeros(len(pos_tab))
    for i, c in enumerate(comps):
        vals = pos_tab[c].to_numpy()
        base = np.where(vals >= 0, bottom_pos, bottom_neg)
        ax.bar(x, vals, bottom=base, color=plotting.SERIES[i], width=0.62, label=labels[c],
               edgecolor="white", linewidth=1.2)
        bottom_pos += np.where(vals >= 0, vals, 0)
        bottom_neg += np.where(vals < 0, vals, 0)
    for xi, tot in zip(x, pos_tab["loss"], strict=True):
        ax.text(xi, tot + 0.06, f"{tot:.2f}%", ha="center", va="bottom", fontsize=10, color=plotting.TEXT,
                weight="bold")
    ax.set_xticks(x, [f"{lab_}\n{n}배치" for lab_, n in zip(["1 (첫 배치)", "2", "3", "4", "5", "6+"], pos_tab["n"],
                                                             strict=True)])
    ax.set_xlabel("캠페인 안 배치 순서")
    ax.set_ylabel("배치 평균 손실 %")
    ax.set_ylim(min(0, bottom_neg.min()) - 0.05, pos_tab["loss"].max() * 1.2)
    ax.legend(ncols=1, loc="upper right", fontsize=8.5)
    plotting.headline(fig, "캠페인 첫 배치의 손실이 가장 크다",
                      "캠페인 안 순서별 배치 평균 손실과 그 구성, 분석 기간, 보정하지 않은 평균")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "analyze_campaign_position.png")

    # ---------------- A2 campaign length ----------------
    camp = analyze.campaigns(f)
    a2 = {}
    for n_min in (2, 3, 4, 5, 6):
        camp["long"] = (camp["n"] >= n_min).astype(int)
        m = smf.wls("wloss ~ long + log_size + C(strength_mg)", camp, weights=camp["n"]).fit()
        a2[str(n_min)] = {"long_campaigns": int(camp["long"].sum()), "effect_pp": float(m.params["long"]),
                          "p": float(m.pvalues["long"])}
    res["A2_campaign_length_threshold_scan"] = a2
    # batch level, n>=3, with and without the first-batch covariate (first is the mediator of campaign length)
    fb_lvl = f.assign(long=(f["campaign_len"] >= 3).astype(int))
    a2b = {}
    for name, form in [("without_first", "loss ~ long + log_size + C(strength_mg)"),
                       ("with_first_mediator", "loss ~ long + first + log_size + C(strength_mg)")]:
        mb = smf.ols(form, fb_lvl).fit(cov_type="cluster", cov_kwds={"groups": cl_all})
        a2b[name] = {"effect_pp": round(float(mb.params["long"]), 3),
                     "ci95": [round(float(v), 3) for v in mb.conf_int().loc["long"]], "p": float(mb.pvalues["long"])}
    a2b["first_share_short_vs_long"] = [round(float(fb_lvl.loc[fb_lvl["long"] == 0, "first"].mean()), 3),
                                        round(float(fb_lvl.loc[fb_lvl["long"] == 1, "first"].mean()), 3)]
    res["A2_batch_level_len_ge3"] = a2b
    c82 = analyze.campaigns(f82)
    c82["long"] = (c82["n"] >= 3).astype(int)
    m2s = smf.wls("wloss ~ long + log_size + C(strength_mg)", c82, weights=c82["n"]).fit()
    res["A2_sensitivity_without_batch82"] = {"effect_pp": round(float(m2s.params["long"]), 3),
                                             "p": float(m2s.pvalues["long"])}
    # dilution model: campaign mean loss = base + excess / n
    camp["inv_n"] = 1 / camp["n"]
    md = smf.wls("mean_loss ~ inv_n + log_size + C(strength_mg)", camp, weights=camp["n"]).fit()
    res["A2_dilution_model"] = {"first_batch_excess_pp": float(md.params["inv_n"]),
                                "ci95": [float(v) for v in md.conf_int().loc["inv_n"]],
                                "p": float(md.pvalues["inv_n"]), "r2": float(md.rsquared)}
    res["A2_campaign_length_distribution"] = camp["n"].describe().round(2).to_dict()
    res["A2_campaign_length_by_strength"] = camp.groupby("strength_mg")["n"].median().to_dict()
    camp.to_csv(OUT / "campaigns.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for s in config.STRENGTHS_MG:
        cs = camp[camp["strength_mg"] == s]
        ax.scatter(cs["n"], cs["mean_loss"], s=22 + 2 * cs["n"], color=plotting.STRENGTH_COLOR[s], alpha=0.75,
                   edgecolor="white", linewidth=0.8, label=f"{s}mg")
    grid = np.linspace(1, camp["n"].max(), 100)
    ref = camp.assign(inv_n=0).iloc[[0]]
    base_mean = float(np.average(md.fittedvalues - md.params["inv_n"] * camp["inv_n"], weights=camp["n"]))
    ax.plot(grid, base_mean + md.params["inv_n"] / grid, color=plotting.TEXT, linewidth=1.6)
    ax.annotate(f"희석 모형: 기준 + {md.params['inv_n']:.2f}%p ÷ 캠페인 길이",
                (grid[12], base_mean + md.params["inv_n"] / grid[12]), xytext=(40, 40), textcoords="offset points",
                fontsize=9, color=plotting.TEXT, arrowprops={"arrowstyle": "-", "color": plotting.TEXT_2, "lw": 0.8})
    del ref
    ax.set_xlabel("캠페인 길이 (배치 수)")
    ax.set_ylabel("캠페인 평균 손실 %")
    ax.legend(loc="upper right", ncols=4, handletextpad=0.2, columnspacing=1.0)
    plotting.headline(fig, "캠페인이 길수록 배치당 손실이 작다",
                      f"캠페인 {len(camp)}개, 점 하나가 한 캠페인(크기는 배치 수). 분석 기간")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "analyze_campaign_length.png")

    # ---------------- A3 controllable-X screen ----------------
    # campaign_len acts through the first-batch share, which this screen adjusts for; it is analysed in A2
    cands = [c for c in variables.rule_candidates() if c != "campaign_len"]
    screen = analyze.rule_screen(f, cands)
    screen.to_csv(OUT / "rule_screen.csv", index=False)
    res["A3_rule_screen_holm_significant"] = screen[screen["p_holm"] < 0.05].round(4).to_dict("records")
    res["A3_rule_screen_top5"] = screen.head(5).round(4).to_dict("records")

    # ---------------- A4 weekend mechanism ----------------
    wk = f.groupby("weekend")[["loss", "startup", "run_waste", "other_tableting", "tbl_speed_0_duration",
                               "tbl_speed_change"]].mean()
    wk["n"] = f.groupby("weekend").size()
    res["A4_weekend_means"] = wk.round(3).reset_index().to_dict("records")
    mw = smf.ols("loss ~ weekend + first + log_size + C(code)", f).fit(
        cov_type="cluster", cov_kwds={"groups": f["campaign_id"].astype("category").cat.codes})
    mw2 = smf.ols("loss ~ weekend + tbl_speed_0_duration + tbl_speed_change + first + log_size + C(code)", f).fit(
        cov_type="cluster", cov_kwds={"groups": f["campaign_id"].astype("category").cat.codes})
    res["A4_weekend_effect"] = {
        "effect_pp": float(mw.params["weekend"]), "ci95": [float(v) for v in mw.conf_int().loc["weekend"]],
        "p": float(mw.pvalues["weekend"]),
        "effect_after_stops_pp": float(mw2.params["weekend"]), "p_after_stops": float(mw2.pvalues["weekend"]),
        "share_weekend": float(f["weekend"].mean()),
    }

    # ---------------- A5 start-up waste mechanism (in-process, not rule material) ----------------
    res["A5_startup_every_batch"] = {
        "share_batches_with_startup_waste": round(float((f["startup_tablets"] > 0).mean()), 3),
        "median_tablets_by_first": f.groupby("first")["startup_tablets"].median().round(0).to_dict(),
    }
    su = f.assign(log_su=np.log(f["startup_tablets"].clip(lower=10)))
    startup_vars = ["Startup_tbl_fill_maxDifference", "SREL_startup_mean", "Startup_main_CompForce_mean",
                    "Startup_tbl_fill_mean"]
    for v in startup_vars:
        su[v + "_z"] = (su[v] - su[v].mean()) / su[v].std()
    form = "log_su ~ first + log_size + " + " + ".join(f"Q('{v}_z')" for v in startup_vars)
    m5 = smf.mixedlm(form, su, groups=su["code"]).fit()
    res["A5_startup_mechanism"] = {
        k: {"coef": round(float(m5.params[k]), 3), "p": round(float(m5.pvalues[k]), 4)}
        for k in m5.params.index if k != "Group Var"
    }

    # ---------------- A6 variance components ----------------
    f["one"] = 1
    vc = {"code": "0 + C(code)", "campaign": "0 + C(campaign_id)", "api_lot": "0 + C(api_batch)"}
    for key, form in [("A6_variance_components_no_fixed", "loss ~ 1"),
                      ("A6_variance_components", "loss ~ first + C(strength_mg)")]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m6 = smf.mixedlm(form, f, groups=f["one"], vc_formula=vc).fit(reml=True)
        comps_var = dict(zip(m6.model.exog_vc.names, (float(v) for v in m6.vcomp), strict=True))
        comps_var["residual"] = float(m6.scale)
        total = sum(comps_var.values())
        out6: dict[str, object] = {k: {"var": round(v, 4), "share": round(v / total, 3)} for k, v in comps_var.items()}
        out6["converged"] = bool(m6.converged)
        out6["warnings"] = sorted({type(w.message).__name__ for w in caught})
        res[key] = out6
    cross = f.groupby("campaign_id")["api_batch"].nunique().describe().round(2).to_dict()
    res["A6_api_lots_per_campaign"] = cross

    # ---------------- A7 residual (unmetered) loss ----------------
    m7 = smf.mixedlm("other_tableting ~ first + log_size + C(strength_mg)", f, groups=f["code"]).fit()
    res["A7_unmetered_loss"] = {k: {"coef": round(float(m7.params[k]), 3), "p": round(float(m7.pvalues[k]), 4)}
                                for k in ("first", "log_size")}
    f["other_tablets"] = f["other_tableting"] * f["size"] / 100
    res["A7_unmetered_tablets_median_by_first"] = f.groupby("first")["other_tablets"].median().round(0).to_dict()

    # ---------------- A8 mean shifts ----------------
    resid_model = smf.ols("np.log(loss.clip(0.05)) ~ C(code) + first + weekend", f).fit()
    f["resid"] = resid_model.resid
    shifts = {}
    for s in (10, 20):
        g = f[f["strength_mg"] == s].sort_values("batch")
        raw = np.log(g["loss"].clip(lower=0.05))
        we_raw = spc.western_electric(raw, spc.imr_limits(raw))
        we_res = spc.western_electric(g["resid"], spc.imr_limits(g["resid"]))
        shifts[str(s)] = {"rule2_raw": int(we_raw["rule2"].sum()), "rule2_after_code_first_weekend":
                          int(we_res["rule2"].sum())}
    res["A8_mean_shift_rule2"] = shifts

    # ---------------- A9 impurities vs API ----------------
    imp = f.dropna(subset=["api_total_impurities"])
    m9 = smf.ols("impurities_total ~ api_total_impurities + api_water + C(code)", imp).fit(
        cov_type="cluster", cov_kwds={"groups": imp["api_batch"]})
    m9b = smf.ols("impurities_total ~ C(code)", imp).fit()
    res["A9_impurities"] = {
        "coef_api_total_impurities": float(m9.params["api_total_impurities"]),
        "p": float(m9.pvalues["api_total_impurities"]),
        "r2_code_only": float(m9b.rsquared), "r2_with_api": float(m9.rsquared), "n": len(imp),
    }

    # ---------------- A11 reverse causation: do poor batches end campaigns? ----------------
    # campaign_len is the realised length. If poor yield ended campaigns early, the last batch would be worse
    # than the middle ones, and short campaigns would carry worse first batches. log_size is constant within a
    # code, so it is left out next to C(code).
    f["last"] = (f["campaign_pos"] == f["campaign_len"]).astype(int)
    g3 = f[f["campaign_len"] >= 3]
    m11a = smf.ols("loss ~ first + last + C(code)", g3).fit(
        cov_type="cluster", cov_kwds={"groups": g3["campaign_id"].astype("category").cat.codes})
    fb = f[f["first"] == 1]
    # HC1, not HC3: codes with a single campaign have leverage 1
    m11b = smf.ols("loss ~ np.log(campaign_len) + C(code)", fb).fit(cov_type="HC1")
    nf = f[f["first"] == 0]
    m11c = smf.ols("loss ~ np.log(campaign_len) + C(code)", nf).fit(
        cov_type="cluster", cov_kwds={"groups": nf["campaign_id"].astype("category").cat.codes})

    def _eff(m: object, k: str) -> dict[str, object]:
        return {"coef": round(float(m.params[k]), 3), "ci95": [round(float(v), 3) for v in m.conf_int().loc[k]],
                "p": round(float(m.pvalues[k]), 4)}

    g2 = f[(f["campaign_len"] >= 2) & (f["first"] == 0)]
    m11d = smf.logit("last ~ loss + C(strength_mg)", g2).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": g2["campaign_id"].astype("category").cat.codes})
    # discrete-time hazard: among batches 2..n of campaigns with >= 3 batches, does loss raise the chance that
    # the batch is the last one, given its position?
    g3h = f[(f["campaign_len"] >= 3) & (f["first"] == 0)]
    m11e = smf.logit("last ~ loss + np.log(campaign_pos) + C(strength_mg)", g3h).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": g3h["campaign_id"].astype("category").cat.codes})
    res["A11_reverse_causation"] = {
        "hazard_last_on_loss_given_position_campaigns_ge3": {**_eff(m11e, "loss"), "n": len(g3h)},
        "logit_last_on_loss_non_first_campaigns_ge2": {**_eff(m11d, "loss"), "n": len(g2)},
        "last_batch_effect_campaigns_ge3": {**_eff(m11a, "last"), "n": len(g3)},
        "first_batch_loss_vs_log_len": {**_eff(m11b, "np.log(campaign_len)"), "n": len(fb)},
        "other_batch_loss_vs_log_len": {**_eff(m11c, "np.log(campaign_len)"), "n": len(nf)},
    }
    f["len_b"] = pd.cut(f["campaign_len"], [0, 1, 2, 4, 8, 99], labels=["1", "2", "3-4", "5-8", "9+"])
    lb = f.groupby(["len_b", "first"], observed=True)["loss"].agg(
        median="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75), n="size").reset_index()
    lb.to_csv(OUT / "loss_by_campaign_length_and_first.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    cats = ["1", "2", "3-4", "5-8", "9+"]
    for i, (fv, lab) in enumerate([(1, "첫 배치"), (0, "나머지 배치")]):
        d = lb[lb["first"] == fv].set_index("len_b").reindex(cats)
        xs = np.arange(len(cats)) + (-0.12 if fv == 1 else 0.12)
        ok = d["median"].notna().to_numpy()
        ax.errorbar(xs[ok], d["median"][ok], yerr=[(d["median"] - d["q1"])[ok], (d["q3"] - d["median"])[ok]],
                    fmt="o", color=plotting.SERIES[i], markersize=8, capsize=0, elinewidth=2.4, label=lab,
                    markeredgecolor="white", markeredgewidth=1)
        for xv, yv, nv in zip(xs[ok], d["q3"][ok], d["n"][ok], strict=True):
            ax.text(xv, yv + 0.08, f"n={int(nv)}", ha="center", fontsize=7.5, color=plotting.TEXT_2)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_xlabel("캠페인 길이 (배치 수, 실현값)")
    ax.set_ylabel("배치 손실 % (중앙값, 사분위 범위)")
    ax.set_ylim(0, 6)
    ax.legend(loc="upper right", ncols=2)
    plotting.headline(fig, "배치 손실은 캠페인 길이와 무관하다: 길이 효과는 첫 배치의 희석이다",
                      "첫 배치와 나머지 배치를 나눠 본 배치 손실(점: 중앙값, 막대: 사분위 범위), 분석 기간")
    plotting.source(fig, "캠페인 길이는 실현값이다. "
                         "손실이 커서 캠페인이 일찍 끝났는지(역인과)는 Analyze A11에서 따로 검정했다")
    plotting.save(fig, config.FIGURES / "analyze_reverse_causation.png")

    # ---------------- A12 in-process variables (association with loss / run waste) ----------------
    inproc = ["SREL_production_mean", "SREL_production_max", "SREL_startup_mean", "tbl_fill_sd", "main_CompForce_sd",
              "tbl_speed_0_duration", "tbl_speed_change", "fom_change", "Startup_tbl_fill_maxDifference"]
    a12 = {}
    for yv in ("loss", "run_waste"):
        scr = analyze.rule_screen(f, inproc, y=yv)
        scr.to_csv(OUT / f"inprocess_screen_{yv}.csv", index=False)
        a12[yv] = scr.round(4).to_dict("records")
    res["A12_inprocess_screen"] = a12

    # ---------------- A10 H1 model ----------------
    feats = variables.predictors("ipc") + H1_FEATURES_EXTRA
    X = f[feats]
    y = f["loss"]
    groups = f["campaign_id"]
    cv = {}
    cv["baseline_strength_mean"] = _cv_baseline(f)
    cv["ridge_all"] = analyze.grouped_cv_mae(
        lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              RidgeCV(alphas=np.logspace(-2, 3, 20))), X, y, groups)
    cv["gbm_all (H1 model)"] = analyze.grouped_cv_mae(h1_model, X, y, groups)
    res["A10_cv_mae"] = {k: {"mean": round(v[0], 4), "sd": round(v[1], 4)} for k, v in cv.items()}

    # out-of-fold residuals -> conformal half-width for the 90% interval (used by H4)
    oof = np.zeros(len(f))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        mdl = h1_model().fit(X.iloc[tr], y.iloc[tr])
        oof[te] = mdl.predict(X.iloc[te])
    half_width_90 = float(np.quantile(np.abs(y - oof), 0.90))
    res["A10_conformal_half_width_90"] = half_width_90
    final = h1_model().fit(X, y)
    with open(config.INTERIM / "h1_model.pkl", "wb") as fh:
        pickle.dump({"model": final, "features": feats, "half_width_90": half_width_90,
                     "strength_means": f.groupby("strength_mg")["loss"].mean().to_dict()}, fh)
    # permutation importance on held-out folds (out of sample), averaged over folds
    imps = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        mdl = h1_model().fit(X.iloc[tr], y.iloc[tr])
        pi = permutation_importance(mdl, X.iloc[te], y.iloc[te], n_repeats=10, random_state=config.SEED,
                                    scoring="neg_mean_absolute_error")
        imps.append(pi.importances_mean)
    imp_tab = pd.DataFrame({"feature": feats, "importance": np.mean(imps, axis=0)}).sort_values(
        "importance", ascending=False)
    imp_tab.to_csv(OUT / "h1_permutation_importance.csv", index=False)
    res["A10_top_features"] = imp_tab.head(10).round(4).to_dict("records")

    (OUT / "analyze_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


def _cv_baseline(f: pd.DataFrame) -> tuple[float, float]:
    maes = []
    for tr, te in GroupKFold(n_splits=5).split(f, f["loss"], f["campaign_id"]):
        means = f.iloc[tr].groupby("strength_mg")["loss"].mean()
        pred = f.iloc[te]["strength_mg"].map(means)
        maes.append(float(np.mean(np.abs(pred - f.iloc[te]["loss"]))))
    return float(np.mean(maes)), float(np.std(maes))


if __name__ == "__main__":
    main()
