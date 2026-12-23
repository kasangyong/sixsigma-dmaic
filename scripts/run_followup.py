"""Follow-up analyses after the holdout, on the analysis period only (exploratory, not pre-registered).

F1 dissolution (secondary Y1): which X move dissolution_min, where its variation sits,
   and how far the mean would have to move to reach a target Ppl
F2 H1 model: partial dependence of the top features (replaces the SHAP step that could not run)
F3 variance components of loss: refit with other optimisers and ML to see whether the shares
   reported in Analyze A6 are stable despite the convergence warning
"""

from __future__ import annotations

import json
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.inspection import partial_dependence

from dmaic import analyze, config, plotting, spc, variables

warnings.filterwarnings("ignore", category=UserWarning)
OUT = config.REPORTS / "followup"
Y_DISS = "dissolution_min"
LSL = 80.0  # stage-1 limit Q+5 with the assumed Q = 75 (Measure section 7)
LABELS = {
    "tbl_speed_0_duration": "정지 시간",
    "size": "배치 크기",
    "fom_change": "충전 장치 속도 변경 횟수",
    "tbl_speed_change": "속도 변경 횟수",
    "campaign_pos": "캠페인 안 순서",
    "Startup_tbl_fill_maxDifference": "시동 충전 깊이 조정 폭 (mm)",
}


def _vc_fit(f: pd.DataFrame, form: str, vc: dict[str, str], **kw: object) -> dict[str, object]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = smf.mixedlm(form, f, groups=f["one"], vc_formula=vc).fit(**kw)
    comps = dict(zip(m.model.exog_vc.names, (float(v) for v in m.vcomp), strict=True))
    comps["residual"] = float(m.scale)
    total = sum(comps.values())
    return {
        "share": {k: round(v / total, 3) for k, v in comps.items()},
        "var": {k: round(v, 4) for k, v in comps.items()},
        "llf": round(float(m.llf), 3),
        "converged": bool(m.converged),
        "warnings": sorted({type(w.message).__name__ for w in caught}),
    }


def f1_dissolution(f: pd.DataFrame, res: dict[str, object]) -> None:
    pre = [c for c in variables.rule_candidates() if c != "campaign_len"]
    skip = set(pre) | {"strength_mg", "size", "campaign_pos"}
    proc = [c for c in variables.predictors("ipc") if c not in skip]
    pre_s = analyze.rule_screen(f, pre, y=Y_DISS).assign(family="배치 전 (원료·설정값)")
    proc_s = analyze.rule_screen(f, proc, y=Y_DISS).assign(family="공정 중·중간품 (연관)")
    screen = pd.concat([pre_s, proc_s], ignore_index=True)
    screen.to_csv(OUT / "dissolution_screen.csv", index=False)
    res["F1_screen_pre_batch"] = pre_s.round(4).head(8).to_dict("records")
    res["F1_screen_pre_batch_holm_sig"] = pre_s[pre_s["p_holm"] < 0.05]["x"].tolist()
    res["F1_screen_inprocess"] = proc_s.round(4).head(10).to_dict("records")
    res["F1_screen_inprocess_holm_sig"] = proc_s[proc_s["p_holm"] < 0.05]["x"].tolist()

    cl = f["campaign_id"].astype("category").cat.codes
    m_first = smf.ols(f"{Y_DISS} ~ first + log_size + C(code)", f).fit(cov_type="cluster", cov_kwds={"groups": cl})
    res["F1_first_batch_effect"] = {
        "coef": round(float(m_first.params["first"]), 3),
        "ci95": [round(float(v), 3) for v in m_first.conf_int().loc["first"]],
        "p": round(float(m_first.pvalues["first"]), 4),
    }
    m_code = smf.ols(f"{Y_DISS} ~ C(code)", f).fit()
    m_str = smf.ols(f"{Y_DISS} ~ C(strength_mg)", f).fit()
    res["F1_r2"] = {"strength_only": round(float(m_str.rsquared), 3), "code": round(float(m_code.rsquared), 3)}
    # pooled over strengths (between-strength differences included), for contrast with the within-code screen
    res["F1_pooled_correlation"] = {
        c: round(float(f[c].astype(float).corr(f[Y_DISS].astype(float))), 3)
        for c in ["strength_mg", "tbl_min_weight", "tbl_max_hardness", "main_CompForce mean", "tbl_tensile"]
    }

    vc = {"code": "0 + C(code)", "campaign": "0 + C(campaign_id)", "api_lot": "0 + C(api_batch)"}
    form_d = f"{Y_DISS} ~ C(strength_mg)"
    fits_d = {m: _vc_fit(f, form_d, vc, reml=True, method=m) for m in ["lbfgs", "powell", "nm"]}
    for drop in ["api_lot", "campaign"]:
        reduced = {k: v for k, v in vc.items() if k != drop}
        fits_d[f"lbfgs_no_{drop}"] = _vc_fit(f, form_d, reduced, reml=True, method="lbfgs")
    full_llf = float(str(fits_d["lbfgs"]["llf"]))
    res["F1_variance_components"] = fits_d
    res["F1_vc_lr_stat"] = {
        drop: round(2 * (full_llf - float(str(fits_d[f"lbfgs_no_{drop}"]["llf"]))), 2)
        for drop in ["api_lot", "campaign"]
    }

    # capability gap per strength: mean needed for a target Ppl at the current spread
    gap: list[dict[str, float]] = []
    for s in config.STRENGTHS_MG:
        cap = spc.ppl(f.loc[f["strength_mg"] == s, Y_DISS], LSL)
        gap.append(
            {
                "strength_mg": s,
                "n": cap.n,
                "mean": round(cap.mean, 2),
                "sd": round(cap.sd, 2),
                "ppl": round(cap.ppl_normal, 2),
                "below_observed": round(cap.frac_below_observed, 3),
                "mean_gain_for_ppl_1_00": round(spc.mean_gain_for_ppl(cap.mean, cap.sd, LSL, 1.0), 2),
                "mean_gain_for_ppl_1_33": round(spc.mean_gain_for_ppl(cap.mean, cap.sd, LSL, 4 / 3), 2),
                "sd_for_ppl_1_00_at_current_mean": round((cap.mean - LSL) / 3, 2),
            }
        )
    res["F1_capability_gap"] = gap

    # how many within-code SDs of the strongest X it would take to close the 20mg gap to Ppl 1.0
    g20 = next(g for g in gap if g["strength_mg"] == 20)
    reach = []
    for _, r in screen.sort_values("p").head(6).iterrows():
        need_sd = g20["mean_gain_for_ppl_1_00"] / abs(r["coef_per_sd"])
        within = f.groupby("code")[r["x"]].transform(lambda s: s - s.mean()) / f[r["x"]].std()
        reach.append(
            {
                "x": r["x"],
                "family": r["family"],
                "coef_per_sd": round(float(r["coef_per_sd"]), 3),
                "p_holm": round(float(r["p_holm"]), 4),
                "sd_needed_for_20mg_ppl_1": round(float(need_sd), 1),
                "within_code_p5_p95_in_sd": [
                    round(float(within.quantile(0.05)), 2),
                    round(float(within.quantile(0.95)), 2),
                ],
            }
        )
    res["F1_lever_reach_20mg"] = reach

    _plot_screen(screen)
    _plot_gap(gap)


def _plot_screen(screen: pd.DataFrame) -> None:
    fams = ["배치 전 (원료·설정값)", "공정 중·중간품 (연관)"]
    top = [screen[screen["family"] == fam].sort_values("p").head(8).iloc[::-1] for fam in fams]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(wspace=0.75)
    for ax, fam, d in zip(axes, fams, top, strict=True):
        y = np.arange(len(d))
        sig = d["p_holm"] < 0.05
        for yi, (_, r), s in zip(y, d.iterrows(), sig, strict=True):
            col = plotting.SERIES[0] if s else plotting.NEUTRAL
            ax.plot(
                [r["coef_per_sd"] - 1.96 * r["se"], r["coef_per_sd"] + 1.96 * r["se"]], [yi, yi], color=col, linewidth=2
            )
            ax.plot(r["coef_per_sd"], yi, "o", color=col, markersize=7, markeredgecolor="white")
        ax.axvline(0, color=plotting.AXIS, linewidth=0.8)
        ax.set_yticks(y, d["x"])
        ax.set_title(fam)
        ax.grid(axis="x", color=plotting.GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("1 SD 높을 때 용출 최솟값 변화 (%p)")
    plotting.headline(
        fig,
        "제품 안에서는 용출을 확실히 움직이는 X를 찾지 못했다",
        "X를 하나씩 넣은 회귀(제품코드·첫 배치 보정, 캠페인 군집 SE)의 95% 구간, p가 작은 8개씩. "
        "파랑 = Holm 보정 뒤 유의(없음)",
    )
    plotting.source(fig, "분석 기간 621배치. 홀드아웃 뒤의 사후 탐색")
    plotting.save(fig, config.FIGURES / "followup_dissolution_screen.png")


def _plot_gap(gap: list[dict[str, float]]) -> None:
    d = pd.DataFrame(gap)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(d))
    for xi, (_, r) in zip(x, d.iterrows(), strict=True):
        col = plotting.STRENGTH_COLOR[int(r["strength_mg"])]
        ax.plot(
            [xi, xi],
            [r["mean"], r["mean"] + r["mean_gain_for_ppl_1_00"]],
            color=plotting.LIGHT,
            linewidth=6,
            solid_capstyle="round",
        )
        ax.plot(xi, r["mean"], "o", color=col, markersize=9, markeredgecolor="white")
        ax.plot(xi, r["mean"] + r["mean_gain_for_ppl_1_00"], "_", color=plotting.TEXT, markersize=18, mew=2)
        ax.annotate(
            f"+{r['mean_gain_for_ppl_1_00']:.1f}%p",
            (xi, r["mean"] + r["mean_gain_for_ppl_1_00"]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=plotting.TEXT,
        )
    ax.axhline(LSL, color=plotting.SERIES[7], linewidth=1, linestyle="--")
    ax.text(
        len(d) - 0.5,
        LSL + 0.3,
        "1단계 하한 80% (Q = 75 가정)",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=plotting.SERIES[7],
    )
    ax.set_xticks(x, [f"{s}mg" for s in d["strength_mg"]])
    ax.set_ylabel("용출 최솟값 평균 %")
    ax.set_xlim(-0.5, len(d) - 0.3)
    plotting.headline(
        fig,
        "Ppl 1.0에 닿으려면 20mg은 평균을 약 6%p, 40mg은 약 9%p 올려야 한다",
        "점 = 현재 평균, 가로선 = 지금 산포에서 Ppl 1.0이 되는 평균",
    )
    plotting.source(fig, "분석 기간 621배치. 규격 Q는 공개되지 않아 가정값")
    plotting.save(fig, config.FIGURES / "followup_dissolution_gap.png")


def f2_partial_dependence(f: pd.DataFrame, res: dict[str, object]) -> None:
    with open(config.INTERIM / "h1_model.pkl", "rb") as fh:
        h1 = pickle.load(fh)
    model, feats = h1["model"], h1["features"]
    X = f[feats].astype(float)
    imp = pd.read_csv(config.REPORTS / "analyze" / "h1_permutation_importance.csv")
    top = imp["feature"].head(6).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
    fig.subplots_adjust(hspace=0.6, wspace=0.15)
    out = {}
    for ax, feat in zip(axes.ravel(), top, strict=True):
        pd_res = partial_dependence(
            model, X, [feat], grid_resolution=30, percentiles=(0.05, 0.95), kind="average", method="brute"
        )
        grid = np.asarray(pd_res["grid_values"][0], dtype=float)
        avg = np.asarray(pd_res["average"][0], dtype=float)
        out[feat] = {
            "grid_min": round(float(grid[0]), 3),
            "grid_max": round(float(grid[-1]), 3),
            "pred_at_min": round(float(avg[0]), 3),
            "pred_at_max": round(float(avg[-1]), 3),
            "range_pp": round(float(avg.max() - avg.min()), 3),
        }
        scale = 1e6 if feat == "size" else 1.0
        ax.plot(grid / scale, avg, color=plotting.SERIES[0], linewidth=2)
        dec = X[feat].dropna().quantile(np.linspace(0.1, 0.9, 9)) / scale
        for v in dec:
            ax.axvline(v, ymin=0, ymax=0.04, color=plotting.TEXT_2, linewidth=0.8)
        ax.set_title(LABELS.get(feat, feat), fontsize=10)
        ax.set_xlabel(f"{feat} (백만 정)" if feat == "size" else feat, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("평균 예측 손실 %")
    plotting.headline(
        fig,
        "예측 손실은 정지·속도 변경이 늘수록 오르고, 배치가 클수록 내려간다",
        "H1 모델(GBM)의 부분 의존도. 다른 변수는 실제 값 그대로 두고 이 변수만 바꿨을 때의 평균 예측. "
        "아래 눈금 = 10~90% 분위",
    )
    plotting.source(fig, "변수끼리 상관이 있으면 부분 의존도는 현실에 없는 조합을 평균한다. 인과 효과가 아니다")
    plotting.save(fig, config.FIGURES / "followup_h1_partial_dependence.png")
    res["F2_partial_dependence"] = out


def f3_variance_components(f: pd.DataFrame, res: dict[str, object]) -> None:
    vc = {"code": "0 + C(code)", "campaign": "0 + C(campaign_id)", "api_lot": "0 + C(api_batch)"}
    form = "loss ~ first + C(strength_mg)"
    # the same call as Analyze A6 (statsmodels default optimiser), to compare its log-likelihood
    fits = {"reml_default_as_in_A6": _vc_fit(f, form, vc, reml=True)}
    for method in ["lbfgs", "bfgs", "powell", "nm", "cg"]:
        try:
            fits[f"reml_{method}"] = _vc_fit(f, form, vc, reml=True, method=method)
        except Exception as e:  # noqa: BLE001  # record a failed optimiser instead of stopping
            fits[f"reml_{method}"] = {"error": type(e).__name__}
    fits["ml_lbfgs"] = _vc_fit(f, form, vc, reml=False, method="lbfgs")
    fits["reml_lbfgs_no_api_lot"] = _vc_fit(
        f, form, {k: v for k, v in vc.items() if k != "api_lot"}, reml=True, method="lbfgs"
    )
    fits["reml_lbfgs_no_campaign"] = _vc_fit(
        f, form, {k: v for k, v in vc.items() if k != "campaign"}, reml=True, method="lbfgs"
    )
    res["F3_variance_components_fits"] = fits
    ok = [
        v
        for k, v in fits.items()
        if k.startswith("reml_") and v.get("converged") and "_no_" not in k and "default" not in k
    ]
    shares = pd.DataFrame([v["share"] for v in ok])
    res["F3_reml_share_range"] = {c: [float(shares[c].min()), float(shares[c].max())] for c in shares.columns}


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    f["one"] = 1
    res: dict[str, object] = {"note": "분석 기간만 사용. 홀드아웃을 연 뒤의 사후 탐색이며 사전 등록하지 않았다"}
    f1_dissolution(f, res)
    f2_partial_dependence(f, res)
    f3_variance_components(f, res)
    (OUT / "followup_results.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
