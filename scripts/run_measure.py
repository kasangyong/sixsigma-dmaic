"""Measure phase: data quality, measurement-system checks, baseline, stability, capability, target.

Analysis period only.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

from dmaic import clean, config, io, losses, plotting, spc

OUT = config.REPORTS / "measure"
LOG_FLOOR = 0.05  # % loss floor before the log transform (2 batches have loss <= 0)


def load() -> pd.DataFrame:
    lab = io.laboratory("analysis")
    proc = io.process_summary("analysis")
    comp = losses.decompose(lab, proc, io.read_normalization())
    table = io.batch_table()
    return clean.batch_frame(lab, proc, comp, table)


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    f = load()
    result: dict[str, object] = {}

    # ---------------- A. data quality (analysis period) ----------------
    lab_raw = io.laboratory("analysis")
    dq = {
        "batches": len(f),
        "hardness_zero_to_missing": int(
            sum((lab_raw[c] == 0).sum() for c in ["tbl_min_hardness", "tbl_max_hardness", "fct_min_hardness",
                                                  "fct_max_hardness"])
        ),
        "tbl_av_hardness_outside_minmax": int(
            ((lab_raw.tbl_av_hardness < lab_raw.tbl_min_hardness)
             | (lab_raw.tbl_av_hardness > lab_raw.tbl_max_hardness)).sum()
        ),
        "batch_yield_gt100": int(f["flag_yield_gt100"].sum()),
        "loss_le_0": int((f["loss"] <= 0).sum()),
        "other_tableting_negative": int(f["flag_other_negative"].sum()),
        "post_tableting_negative": int((f["post_tableting"] < 0).sum()),
        "api_blank_to_missing": {c: int(lab_raw[c].isna().sum()) for c in
                                 ["api_water", "api_total_impurities", "api_l_impurity", "api_ps01"]},
        "weight_missing": int(lab_raw["tbl_min_weight"].isna().sum()),
        "flag_any": int(f["flag_any"].sum()),
    }
    result["data_quality"] = dq

    # ---------------- B. measurement system checks ----------------
    cnt = clean.counter_yield(io.timeseries("analysis"), f)
    f = f.merge(cnt[["batch", "counter_yield", "ts_incomplete", "counter_mismatch"]], on="batch", validate="one_to_one")
    f.to_parquet(config.INTERIM / "measure_frame_analysis.parquet", index=False)
    dq["ts_incomplete"] = int(f["ts_incomplete"].sum())
    cnt.to_csv(OUT / "yield_vs_counter.csv", index=False)
    d = cnt["diff"]
    result["yield_agreement"] = {
        "median_diff_pp": float(d.median()),
        "iqr_pp": [float(d.quantile(0.25)), float(d.quantile(0.75))],
        "share_within_1pp": float((d.abs() <= 1).mean()),
        "share_within_resolution": float((d.abs() <= cnt["resolution_pp"]).mean()),
        "n_abs_gt_5pp": int((d.abs() > 5).sum()),
        "batches_abs_gt_5pp": cnt.loc[d.abs() > 5, ["batch", "strength_mg", "tbl_yield", "counter_yield"]]
        .round(2).to_dict("records"),
        "resolution_pp_by_size": cnt.groupby("size")["resolution_pp"].first().round(3).to_dict(),
    }
    core = d[d.abs() <= 5]
    robust_sd = float(1.4826 * (core - core.median()).abs().median())
    per_system = robust_sd / np.sqrt(2)
    within_sd = f.groupby("strength_mg")["loss"].std()
    result["msa_proxy"] = {
        "robust_sd_diff_pp": robust_sd,
        "per_system_sd_pp_if_split_equally": per_system,
        "within_strength_loss_sd": within_sd.round(3).to_dict(),
        "grr_like_ratio": (per_system / within_sd).round(3).to_dict(),
        "n_diff_gt_2pp": int((d > 2).sum()),
        "batches_diff_2_to_5pp": cnt.loc[(d > 2) & (d <= 5), "batch"].tolist(),
    }
    sd_by_strength = f.groupby("strength_mg")["dissolution_min"].std()
    result["resolution"] = {
        "dissolution_step_pct": 1.0,
        "dissolution_sd_by_strength": sd_by_strength.round(2).to_dict(),
        "dissolution_step_over_6sd": (1.0 / (6 * sd_by_strength)).round(3).to_dict(),
        "hardness_step_N": 0.98,
        "yield_decimals": 3,
        "startup_waste_step": "1 tablet",
    }

    fig, ax = plt.subplots(figsize=(7, 3.4))
    mean_pair = (cnt["tbl_yield"] + cnt["counter_yield"]) / 2
    ok = d.abs() <= 5
    ax.scatter(mean_pair[ok], d[ok], s=14, color=plotting.SERIES[0], alpha=0.6, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color=plotting.NEUTRAL, linewidth=0.8)
    ax.axhline(d.median(), color=plotting.SERIES[1], linewidth=1.5, linestyle="--")
    ax.text(mean_pair[ok].min(), d.median() + 0.15, f"중앙값 {d.median():+.2f}%p", color=plotting.TEXT, fontsize=9)
    ax.set_xlabel("두 수율의 평균 (%)")
    ax.set_ylabel("기록 수율 - 계수기 수율 (%p)")
    ax.set_title(f"타정 수율 기록과 계수기의 일치 (|차이| ≤ 5%p인 {ok.sum()}배치, 나머지 {(~ok).sum()}배치는 표에)")
    plotting.save(fig, config.FIGURES / "measure_yield_agreement.png")

    # ---------------- C. baseline and stability ----------------
    base = (
        f.groupby("strength_mg")
        .agg(
            batches=("batch", "size"),
            campaigns=("campaign_id", "nunique"),
            mean_loss=("loss", "mean"),
            median_loss=("loss", "median"),
            p25=("loss", lambda s: s.quantile(0.25)),
            p75=("loss", lambda s: s.quantile(0.75)),
            p90=("loss", lambda s: s.quantile(0.9)),
            lost_tablets=("lost_tablets", "sum"),
        )
        .reset_index()
    )
    base.to_csv(OUT / "baseline_by_strength.csv", index=False)
    result["baseline_overall"] = {
        "mean_loss": float(f["loss"].mean()),
        "median_loss": float(f["loss"].median()),
        "size_weighted_loss": float(f["lost_tablets"].sum() / f["size"].sum() * 100),
        "skew_loss": float(f["loss"].skew()),
        "skew_log_loss": float(np.log(f["loss"].clip(lower=LOG_FLOOR)).skew()),
    }

    f["log_loss"] = np.log(f["loss"].clip(lower=LOG_FLOOR))
    signals = []
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=False)
    for ax, s in zip(axes, config.STRENGTHS_MG, strict=True):
        g = f[f["strength_mg"] == s].sort_values("batch")
        lim = spc.imr_limits(g["log_loss"])
        we = spc.western_electric(g["log_loss"], lim)
        we.index = g.index
        flagged = g.join(we)
        hit = flagged[flagged[["rule1", "rule2", "rule3"]].any(axis=1)]
        for _, r in hit.iterrows():
            signals.append(
                {"strength_mg": s, "batch": int(r["batch"]), "loss": round(float(r["loss"]), 3),
                 "campaign_id": r["campaign_id"], "campaign_pos": int(r["campaign_pos"]),
                 "rules": [k for k in ("rule1", "rule2", "rule3") if r[k]]}
            )
        x = np.arange(len(g))
        shown = np.exp(g["log_loss"]).to_numpy()  # loss <= 0 is drawn at the log floor
        ax.plot(x, shown, color=plotting.STRENGTH_COLOR[s], linewidth=1, marker="o", markersize=2.5)
        for v, style in ((lim.center, "-"), (lim.ucl, "--"), (lim.lcl, "--")):
            ax.axhline(np.exp(v), color=plotting.NEUTRAL, linewidth=1, linestyle=style)
        r1 = flagged["rule1"].to_numpy()
        ax.scatter(x[r1], shown[r1], s=40, facecolor="none", edgecolor=plotting.TEXT, linewidth=1.2,
                   zorder=4)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("손실 % (로그)")
        ax.set_title(f"{s}mg · {len(g)}배치 · 관리 한계 밖 {int(r1.sum())}개 (빈 원) · 손실 ≤ 0은 {LOG_FLOOR}%에 표시",
                     fontsize=10)
        ax.grid(axis="x", visible=False)
        result.setdefault("imr_log_loss", {})[str(s)] = {  # type: ignore[union-attr]
            "center_pct": float(np.exp(lim.center)),
            "ucl_pct": float(np.exp(lim.ucl)),
            "lcl_pct": float(np.exp(lim.lcl)),
            "rule1": int(we["rule1"].sum()),
            "rule2": int(we["rule2"].sum()),
            "rule3": int(we["rule3"].sum()),
        }
    axes[-1].set_xlabel("배치 순서 (함량 안에서, 시간순)")
    fig.suptitle("배치 수율 손실 I 관리도 (로그 척도, 분석 기간)", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    plotting.save(fig, config.FIGURES / "measure_imr_loss.png")
    pd.DataFrame(signals).to_csv(OUT / "control_chart_signals.csv", index=False)

    # rule-2 signals as episodes (consecutive flagged points) and the campaigns they sit in
    sig = pd.DataFrame(signals)
    episodes: dict[str, object] = {}
    for s_mg in (10, 20):
        g = f[f["strength_mg"] == s_mg].sort_values("batch").reset_index(drop=True)
        r2 = sig[(sig["strength_mg"] == s_mg) & sig["rules"].map(lambda r: "rule2" in r)]["batch"]
        flag = g["batch"].isin(r2).to_numpy()
        starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
        episodes[str(s_mg)] = {
            "points": int(flag.sum()),
            "episodes": int(len(starts)),
            "campaigns": sorted(g.loc[flag, "campaign_id"].unique().tolist()),
        }
    result["rule2_episodes"] = episodes

    # limits recomputed without the rule-1 points
    recomputed = {}
    for s_mg in config.STRENGTHS_MG:
        g = f[f["strength_mg"] == s_mg].sort_values("batch")
        r1 = sig[(sig["strength_mg"] == s_mg) & sig["rules"].map(lambda r: "rule1" in r)]["batch"]
        kept = g[~g["batch"].isin(r1)]
        lim = spc.imr_limits(kept["log_loss"])
        out_now = ((g["log_loss"] > lim.ucl) | (g["log_loss"] < lim.lcl)).sum()
        recomputed[str(s_mg)] = {"ucl_pct": float(np.exp(lim.ucl)), "lcl_pct": float(np.exp(lim.lcl)),
                                 "points_outside": int(out_now)}
    result["imr_recomputed_without_rule1"] = recomputed

    # campaign-level chart: mean log loss per campaign (design M-5)
    camp = (f.groupby("campaign_id").agg(strength_mg=("strength_mg", "first"), first_batch=("batch", "min"),
                                         log_loss=("log_loss", "mean"), n=("batch", "size"))
            .sort_values("first_batch"))
    fig, axes = plt.subplots(4, 1, figsize=(9, 8))
    camp_res = {}
    for ax, s_mg in zip(axes, config.STRENGTHS_MG, strict=True):
        g = camp[camp["strength_mg"] == s_mg]
        lim = spc.imr_limits(g["log_loss"])
        we = spc.western_electric(g["log_loss"], lim)
        x = np.arange(len(g))
        ax.plot(x, np.exp(g["log_loss"]), color=plotting.STRENGTH_COLOR[s_mg], linewidth=1.2, marker="o",
                markersize=3.5)
        for v, style in ((lim.center, "-"), (lim.ucl, "--"), (lim.lcl, "--")):
            ax.axhline(np.exp(v), color=plotting.NEUTRAL, linewidth=1, linestyle=style)
        r1 = we["rule1"].to_numpy()
        ax.scatter(x[r1], np.exp(g["log_loss"]).to_numpy()[r1], s=40, facecolor="none", edgecolor=plotting.TEXT,
                   linewidth=1.2, zorder=4)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("손실 % (로그)")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{s_mg}mg · 캠페인 {len(g)}개 · 한계 밖 {int(r1.sum())} · 한쪽 9연속 {int(we['rule2'].sum())}",
                     fontsize=10)
        camp_res[str(s_mg)] = {"campaigns": len(g), "rule1": int(we["rule1"].sum()), "rule2": int(we["rule2"].sum()),
                               "rule3": int(we["rule3"].sum())}
    axes[-1].set_xlabel("캠페인 순서 (함량 안에서, 시간순)")
    fig.suptitle("캠페인 평균 손실 I 관리도 (기하평균, 로그 척도)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plotting.save(fig, config.FIGURES / "measure_campaign_chart.png")
    result["campaign_chart"] = camp_res

    # loss component of the rule-1 high points
    high = pd.DataFrame(signals)
    if not high.empty:
        high = high[high["rules"].map(lambda r: "rule1" in r)].merge(
            f[["batch", "startup", "run_waste", "other_tableting", "post_tableting", "size", "code"]], on="batch"
        )
        high.to_csv(OUT / "special_cause_candidates.csv", index=False)
        result["special_cause_candidates"] = high.round(3).drop(columns=["rules"]).to_dict("records")

    # ---------------- D. post-tableting loss ----------------
    post = f["post_tableting"]
    result["post_tableting"] = {
        "mean": float(post.mean()),
        "sd": float(post.std()),
        "share_abs_le_0_5": float((post.abs() <= 0.5).mean()),
        "share_negative": float((post < 0).mean()),
        "by_strength_mean": f.groupby("strength_mg")["post_tableting"].mean().round(3).to_dict(),
    }

    # ---------------- E. dissolution capability ----------------
    cap_rows = []
    for s in config.STRENGTHS_MG:
        x = f.loc[f["strength_mg"] == s, "dissolution_min"]
        for q in (75, 80):
            for label, lsl in (("S1 (6개 모두 ≥ Q+5)", q + 5), ("S2 개별 하한 (≥ Q-15)", q - 15)):
                c = spc.ppl(x, lsl)
                cap_rows.append({"strength_mg": s, "Q": q, "criterion": label, **c.__dict__})
    cap = pd.DataFrame(cap_rows)
    cap.to_csv(OUT / "dissolution_capability.csv", index=False)

    # ---------------- F. target: startup-waste entitlement ----------------
    f["startup_tablets"] = f["startup"] * f["size"] / 100
    q1 = f.groupby("size")["startup_tablets"].transform(lambda s: s.quantile(0.25))
    gap = (f["startup_tablets"] - q1).clip(lower=0)
    total_loss = float(f["lost_tablets"].sum())
    first = f["campaign_pos"] == 1
    w_strength = f.groupby("strength_mg")["size"].sum() / f["size"].sum()
    loss_s = f.groupby("strength_mg")["lost_tablets"].sum() / f.groupby("strength_mg")["size"].sum() * 100
    lost_after = f["lost_tablets"] - gap / 2
    loss_s_after = lost_after.groupby(f["strength_mg"]).sum() / f.groupby("strength_mg")["size"].sum() * 100
    target_std = {
        "strength_weights_analysis": w_strength.round(4).to_dict(),
        "baseline_by_strength_pct": loss_s.round(3).to_dict(),
        "goal_by_strength_pct": loss_s_after.round(3).to_dict(),
        "baseline_standardised_pct": float((w_strength * loss_s).sum()),
        "goal_standardised_pct": float((w_strength * loss_s_after).sum()),
        "gap_from_first_batches_tablets": float(gap[first].sum()),
        "gap_from_other_batches_tablets": float(gap[~first].sum()),
        "size_groups_with_lt_16_batches": f.groupby("size").size().loc[lambda x: x < 16].to_dict(),
    }
    result["target_standardised"] = target_std
    target = {
        "startup_tablets_total": float(f["startup_tablets"].sum()),
        "gap_to_best_quartile_tablets": float(gap.sum()),
        "goal_close_half_gap_tablets": float(gap.sum() / 2),
        "goal_share_of_total_loss": float(gap.sum() / 2 / total_loss),
        "baseline_size_weighted_loss_pct": float(total_loss / f["size"].sum() * 100),
        "goal_size_weighted_loss_pct": float((total_loss - gap.sum() / 2) / f["size"].sum() * 100),
        "baseline_startup_tablets_per_batch_median": float(f["startup_tablets"].median()),
    }
    result["target"] = target

    (OUT / "measure_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(base.round(3).to_string())
    print(cap.round(3).to_string())


if __name__ == "__main__":
    main()
