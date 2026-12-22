"""Improve phase on the analysis period only.

I1 main rule (campaign length >= 3): expected H2 effect, strength-stratified campaign bootstrap, the exact
   strength weights of the pooled estimator, and per-strength effects saved for the holdout comparison (H2')
I2 sensitivities of the expected effect: without batch 82, 1/n continuous model
I3 plant-level benefit: campaign-merge planning scenario (main, start-up-only lower bound, without batch 82)
I4 secondary rules (lactose sieve upper limit, cylinder height within product): expected effects
I5 power of the proposed changeover DOE
"""

from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from dmaic import analyze, config, improve, plotting

OUT = config.REPORTS / "improve"
ANALYSIS_MONTHS = 17  # 2018-11 .. 2020-03
GAPS = (1, 2, 3)


def _ci(a: np.ndarray) -> list[float]:
    a = a[~np.isnan(a)]
    return [round(float(np.quantile(a, 0.025)), 3), round(float(np.quantile(a, 0.975)), 3)]


def _first_effect_by_strength(d: pd.DataFrame, y: str = "loss") -> dict[int, float]:
    """Within each strength: y ~ first + product-code dummies (code fixed effects)."""
    out = {}
    for s in sorted(d["strength_mg"].unique()):
        g = d[d["strength_mg"] == s]
        codes = sorted(g["code"].unique())
        cols = [np.ones(len(g)), (g["campaign_pos"] == 1).to_numpy(float)]
        cols += [(g["code"] == c).to_numpy(float) for c in codes[1:]]
        beta, *_ = np.linalg.lstsq(np.column_stack(cols), g[y].to_numpy(float), rcond=None)
        out[int(s)] = float(beta[1])
    return out


def _inv_n(d: pd.DataFrame) -> float:
    d = d.assign(inv_n=1 / d["campaign_len"])
    return improve.h2_effect(d, rule_col="inv_n")


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    f["comply"] = improve.comply_campaign_length(f)
    strengths = list(config.STRENGTHS_MG)
    res: dict[str, object] = {}

    # ---------------- I1 main rule ----------------
    judge = improve.h2_judge(f)
    est = float(judge["effect"])  # type: ignore[arg-type]  # status is "ok" on the analysis period
    boot = improve.campaign_bootstrap(f, improve.h2_effect, config.N_BOOT, config.SEED)
    camp = f.groupby("campaign_id").agg(comply=("comply", "first"), s=("strength_mg", "first"))
    by_s = improve.effect_by_strength(f)
    w_an = improve.implicit_strength_weights(f)

    def by_s_vec(d: pd.DataFrame) -> np.ndarray:
        e = improve.effect_by_strength(d)
        return np.array([e.get(s, np.nan) for s in strengths])

    # per-strength effects, bootstrapped together (same campaign draws), kept for the H2' comparison at unlock
    collected: list[np.ndarray] = []

    def collect(d: pd.DataFrame) -> float:
        collected.append(by_s_vec(d))
        return 0.0

    improve.campaign_bootstrap(f, collect, config.N_BOOT, config.SEED)
    draws = np.vstack(collected)
    np.savez(OUT / "effect_by_strength_bootstrap.npz", strengths=np.array(strengths), draws=draws,
             point=np.array([by_s.get(s, np.nan) for s in strengths]))
    res["I1_main_rule"] = {
        "rule": f"campaign length >= {improve.MIN_LEN} batches",
        "estimator": "improve.h2_judge: OLS loss ~ comply + log(size) + strength; no first-batch covariate (mediator)",
        "expected_effect_pp": round(est, 3), "ci95_campaign_bootstrap": _ci(boot),
        "one_sided_p_boot_ge0": float((boot[~np.isnan(boot)] >= 0).mean()),
        "bootstrap_dropped_degenerate": int(np.isnan(boot).sum()),
        "campaigns_comply": int(camp["comply"].sum()), "campaigns_not": int((camp["comply"] == 0).sum()),
        "campaigns_not_by_strength": {int(k): int(v) for k, v in
                                      camp[camp["comply"] == 0].groupby("s").size().items()},
        "batches_comply": int(f["comply"].sum()), "batches_not": int((f["comply"] == 0).sum()),
        "effect_by_strength_pp": {k: round(v, 3) for k, v in by_s.items()},
        "effect_by_strength_ci95": {s: _ci(draws[:, i]) for i, s in enumerate(strengths)},
        "effect_by_strength_bootstrap_dropped": {s: int(np.isnan(draws[:, i]).sum()) for i, s in enumerate(strengths)},
        "implicit_strength_weights_analysis": {k: round(v, 3) for k, v in w_an.items()},
        "check_sum_w_times_effect_by_strength": round(sum(w_an[s] * by_s[s] for s in by_s), 3),
    }
    np.save(OUT / "main_rule_bootstrap.npy", boot)

    # ---------------- I2 sensitivities ----------------
    f82 = f[f["batch"] != 82]
    b82 = improve.campaign_bootstrap(f82, improve.h2_effect, config.N_BOOT, config.SEED)
    b_inv = improve.campaign_bootstrap(f, _inv_n, config.N_BOOT, config.SEED)
    res["I2_sensitivity"] = {
        "without_batch82": {"effect_pp": round(improve.h2_effect(f82), 3), "ci95": _ci(b82)},
        "inv_n_model": {"coef_pp": round(_inv_n(f), 3), "ci95": _ci(b_inv),
                        "meaning": "loss difference between a 1-batch campaign and an infinitely long one"},
    }

    # ---------------- I3 plant-level benefit: merge planning scenario ----------------
    order = f.groupby("campaign_id")["batch"].min()
    camps = f.groupby("campaign_id").agg(code=("code", "first"), strength_mg=("strength_mg", "first"),
                                          size=("size", "first"), n=("batch", "size"), ym0=("start_ym", "min"),
                                          ym1=("start_ym", "max")).reset_index()
    camps["order"] = camps["campaign_id"].map(order)
    camps["m0"] = improve.month_index(camps["ym0"])
    camps["m1"] = improve.month_index(camps["ym1"])
    max_len = {int(k): int(v) for k, v in camps.groupby("strength_mg")["n"].max().items()}
    produced = f.groupby("strength_mg")["size"].sum()
    lost = f.groupby("strength_mg")["lost_tablets"].sum()
    tw = json.loads((config.REPORTS / "measure" / "measure_results.json").read_text(encoding="utf-8"))
    weights = {int(k): v for k, v in tw["target_standardised"]["strength_weights_analysis"].items()}
    goal = tw["target_standardised"]["goal_standardised_pct"]
    base_std = tw["target_standardised"]["baseline_standardised_pct"]
    # standardisation weights are the analysis tablet shares, so the gap in tablets is gap% x all tablets
    gap_tablets = (base_std - goal) / 100 * float(produced.sum())

    def savings(plan: pd.DataFrame, eff: dict[int, float]) -> pd.Series:
        if plan.empty:
            return pd.Series(0.0, index=produced.index)
        t = plan.assign(saved=[eff[s] / 100 * z for s, z in zip(plan["strength_mg"], plan["size"], strict=True)])
        return t.groupby("strength_mg")["saved"].sum().reindex(produced.index, fill_value=0.0)

    def standardised(saved: pd.Series) -> float:
        return float(sum(weights[s] * (lost[s] - saved[s]) / produced[s] * 100 for s in produced.index))

    effects = {
        "main_total_first_effect": (f, "loss"),
        "lower_bound_startup_only": (f, "startup"),
        "without_batch82": (f82, "loss"),
    }
    i3: dict[str, object] = {"max_len_by_strength": max_len, "goal_gap_tablets_period": round(gap_tablets),
                             "first_effect_by_strength_pp": {}}
    for name, (d0, y) in effects.items():
        i3["first_effect_by_strength_pp"][name] = {  # type: ignore[index]
            k: round(v, 3) for k, v in _first_effect_by_strength(d0, y).items()}
    for g in GAPS:
        plan = improve.merge_plan(camps, max_gap_months=g, max_len=max_len)
        plan.to_csv(OUT / f"merge_plan_gap{g}.csv", index=False)
        row: dict[str, object] = {
            "changeovers_removed": len(plan),
            "by_strength": {int(k): int(v) for k, v in plan.groupby("strength_mg").size().items()},
            "campaigns_after": len(camps) - len(plan), "max_pull_forward_months": int(plan["pull_forward"].max()),
        }
        for name, (d0, y) in effects.items():
            sv = savings(plan, _first_effect_by_strength(d0, y))
            entry: dict[str, object] = {
                "saved_tablets_period": round(float(sv.sum())),
                "saved_tablets_per_year": round(float(sv.sum()) / ANALYSIS_MONTHS * 12),
                "standardised_loss_after_pct": round(standardised(sv), 3),
                "share_of_gap_to_goal_closed": round((base_std - standardised(sv)) / (base_std - goal), 2),
            }
            if name == "main_total_first_effect":
                bs = improve.campaign_bootstrap(
                    d0, lambda d, p=plan: standardised(savings(p, _first_effect_by_strength(d))), config.N_BOOT,
                    config.SEED)
                bt = improve.campaign_bootstrap(
                    d0, lambda d, p=plan: float(savings(p, _first_effect_by_strength(d)).sum()), config.N_BOOT,
                    config.SEED)
                entry["standardised_after_ci95"] = _ci(bs)
                entry["saved_ci95"] = [round(v) for v in _ci(bt)]
            row[name] = entry
        i3[str(g)] = row
    i3["baseline_standardised_pct"] = round(base_std, 3)
    i3["goal_standardised_pct"] = round(goal, 3)
    res["I3_merge_scenario"] = i3

    # ---------------- I4 secondary rules ----------------
    lac_lim = float(f["lactose_sieve0045"].median())
    cyl_med = f.groupby("code")["cyl_height_mean"].median()
    lac_ok = (f["lactose_sieve0045"] <= lac_lim).where(f["lactose_sieve0045"].notna())
    cyl_ok = (f["cyl_height_mean"] >= f["code"].map(cyl_med)).where(f["cyl_height_mean"].notna())
    i4: dict[str, object] = {}
    for name, ok, defn in [
        ("R2a_lactose_sieve0045", lac_ok, f"lactose residue on 0.045 mm <= {lac_lim} % (analysis median)"),
        ("R2b_cyl_height", cyl_ok, "cylinder height >= analysis-period median of the same product code"),
    ]:
        d = f.assign(comply=improve.comply_by_majority(f, ok)).dropna(subset=["comply"])
        e = improve.h2_effect(d, with_first=True)
        b = improve.campaign_bootstrap(d, lambda x: improve.h2_effect(x, with_first=True), config.N_BOOT,
                                       config.SEED)
        cc = d.groupby("campaign_id")["comply"].first()
        i4[name] = {"definition": defn, "expected_effect_pp": round(e, 3), "ci95": _ci(b),
                    "campaigns_comply": int(cc.sum()), "campaigns_not": int((cc == 0).sum()),
                    "campaigns_tied_or_missing": int(f["campaign_id"].nunique() - len(cc))}
        if name.startswith("R2a"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.ols("loss ~ comply + np.log(size) + C(strength_mg) + first", d).fit(
                    cov_type="cluster", cov_kwds={"groups": d["lactose_batch"].astype("category").cat.codes})
            i4[name]["lot_cluster_ci95"] = [round(float(v), 3) for v in m.conf_int().loc["comply"]]  # type: ignore[index]
            i4[name]["distinct_values"] = {str(k): int(v) for k, v in
                                           f["lactose_sieve0045"].value_counts().sort_index().items()}
            i4[name]["lactose_lots"] = int(f["lactose_batch"].nunique())
            i4[name]["lactose_lots_not_complying"] = int(
                f.loc[f["lactose_sieve0045"] > lac_lim, "lactose_batch"].nunique())
    res["I4_secondary_rules"] = i4
    res["I4_thresholds"] = {"lactose_sieve0045_limit": lac_lim,
                            "cyl_height_median_by_code": {int(k): round(float(v), 4) for k, v in cyl_med.items()}}

    # ---------------- I5 DOE power (changeover / start-up procedure) ----------------
    fb = f[(f["campaign_pos"] == 1) & (f["batch"] != 82)]
    sd = {}
    for y in ("loss", "startup", "other_tableting"):
        codes = sorted(fb["code"].unique())
        X = np.column_stack([np.ones(len(fb))] + [(fb["code"] == c).to_numpy(float) for c in codes[1:]])
        beta, *_ = np.linalg.lstsq(X, fb[y].to_numpy(float), rcond=None)
        resid = fb[y].to_numpy(float) - X @ beta
        sd[y] = float(np.sqrt(resid @ resid / (len(fb) - X.shape[1])))
    # 2^(4-1) x 2 replicates = 16 runs; error df = 16 - 1 - 7 (main effects and aliased 2fi) - 3 (4 blocks) = 5
    power = {f"sigma_{sg}": {str(dl): round(improve.factorial_power(dl, sg, 16, 5), 2) for dl in (0.3, 0.5, 0.7, 1.0)}
             for sg in (0.5, 1.0)}
    runs_needed = {}
    for dl in (0.3, 0.5):
        n = 16
        while improve.factorial_power(dl, sd["startup"], n, n - 11) < 0.8:
            n += 2
        runs_needed[str(dl)] = n
    res["I5_doe_power"] = {"residual_sd_first_batches_code_fe_excl82": {k: round(v, 3) for k, v in sd.items()},
                           "n_first_batches": len(fb), "power_16_runs_df5": power,
                           "runs_for_80pct_power_on_startup": runs_needed,
                           "changeovers_per_month_analysis": round(f["campaign_id"].nunique() / ANALYSIS_MONTHS, 1)}

    (OUT / "improve_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))

    # figure: expected effect, its sensitivity, and the per-strength effects with the estimator's weights
    rows = [("주 추정 (전 함량, 분석 기간)", est, _ci(boot)), ("배치 82 제외", improve.h2_effect(f82), _ci(b82))]
    rows += [(f"{s}mg (추정식 가중치 {w_an[s]:.2f})", by_s[s], _ci(draws[:, i])) for i, s in enumerate(strengths)]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (_lab, v, ci) in enumerate(rows):
        col = plotting.TEXT if i < 2 else plotting.STRENGTH_COLOR[strengths[i - 2]]
        ax.plot([ci[0], ci[1]], [i, i], color=col, linewidth=2.6, alpha=0.35 if i >= 2 else 0.5,
                solid_capstyle="round")
        ax.scatter([v], [i], s=70, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(1.02, i, f"{v:+.2f}", va="center", fontsize=10, color=plotting.TEXT, weight="bold",
                transform=ax.get_yaxis_transform())
        ax.text(1.12, i, f"({ci[0]:+.2f} ~ {ci[1]:+.2f})", va="center", fontsize=8.5, color=plotting.TEXT_2,
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=plotting.AXIS, linewidth=1)
    ax.axhline(1.5, color=plotting.GRID, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=plotting.TEXT)
    ax.invert_yaxis()
    ax.set_xlim(min(r[2][0] for r in rows) - 0.2, max(r[2][1] for r in rows) + 0.3)
    ax.text(1.02, -0.75, "효과", fontsize=8.5, color=plotting.TEXT_2, transform=ax.get_yaxis_transform())
    ax.text(1.12, -0.75, "95% 구간", fontsize=8.5, color=plotting.TEXT_2, transform=ax.get_yaxis_transform())
    ax.set_xlabel("캠페인 길이 ≥ 3 배치의 손실 차이 (%p, 0 = 차이 없음). 선은 95% 캠페인 부트스트랩 구간")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    plotting.headline(fig, f"3배치 이상 캠페인의 손실은 배치당 {abs(est):.2f}%p 낮다 (분석 기간)",
                      "주 규칙의 예상 효과(H2')와 함량별 효과. 지킨 캠페인과 안 지킨 캠페인의 배치 비교라 공장 전체로 "
                      "그대로 옮겨지는 값은 아니다")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "improve_expected_effect.png")

    # figure: merge scenario as a dot plot on a zoomed scale (values differ by tenths of a point)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    labels = ["현재"] + [f"병합\n앞당김 ≤ {g}개월" for g in GAPS]
    main_v = [base_std] + [i3[str(g)]["main_total_first_effect"]["standardised_loss_after_pct"]  # type: ignore[index]
                           for g in GAPS]
    low_v = [i3[str(g)]["lower_bound_startup_only"]["standardised_loss_after_pct"] for g in GAPS]  # type: ignore[index]
    ci = [i3[str(g)]["main_total_first_effect"]["standardised_after_ci95"] for g in GAPS]  # type: ignore[index]
    x = np.arange(len(labels))
    ax.axhline(goal, color=plotting.SERIES[7], linewidth=1.6)
    ax.text(len(labels) - 0.5, goal, f" 목표 {goal:.2f}%", ha="left", va="center", fontsize=9.5,
            color=plotting.SERIES[7], weight="bold", clip_on=False)
    for xi, c in zip(x[1:], ci, strict=True):
        ax.plot([xi, xi], c, color=plotting.SERIES[0], linewidth=2.6, alpha=0.35)
    ax.scatter(x[1:], low_v, marker="D", s=46, color="white", edgecolor=plotting.SERIES[1], linewidth=1.6, zorder=3,
               label="하한: 시동 폐기 몫만 줄 때")
    ax.scatter(x[:1], main_v[:1], s=110, color=plotting.NEUTRAL, edgecolor="white", linewidth=1.5, zorder=4)
    ax.scatter(x[1:], main_v[1:], s=110, color=plotting.SERIES[0], edgecolor="white", linewidth=1.5, zorder=4,
               label="병합 후: 첫 배치 총손실 효과로 계산 (선: 95% 구간)")
    for xi, v in zip(x, main_v, strict=True):
        ax.text(xi + 0.09, v, f"{v:.2f}%", va="center", fontsize=10, color=plotting.TEXT, weight="bold")
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    lo = min(goal, min(c[0] for c in ci)) - 0.04
    hi = max(base_std, max(low_v), max(c[1] for c in ci)) + 0.05
    ax.set_ylim(lo, hi)
    ax.set_ylabel("함량 표준화 손실 %")
    ax.legend(loc="lower left", fontsize=8.5)
    best = min(main_v[1:])
    verdict = "목표에는 못 미친다" if best > goal else "목표에 닿는다"
    plotting.headline(fig, f"같은 제품 캠페인을 합치면 {base_std:.2f}% → {best:.2f}%: {verdict}",
                      "분석 기간 생산 계획을 병합 규칙으로 다시 짜서 재현했다. 세로축은 0에서 시작하지 않는다")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "improve_merge_scenario.png")


if __name__ == "__main__":
    main()
