"""Evidence for the 8D on batch 82 (analysis period only).

Tests the record-error hypothesis first: recorded tablet yield 90.431 % against the press counter, the weight RSD
against its min/max, and the process summary against the same product code.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from dmaic import analyze, config, io, plotting

OUT = config.REPORTS / "8d"
BATCH = 82
CORRECTED_TBL_YIELD = 98.431  # hypothesis: one digit written as 0 instead of 8
RECON_THRESHOLD_PP = 2.0


def _corrected(fr: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    """Scenario H-record: loss and lost tablets of batch 82 recomputed with tbl_yield 98.431."""
    new_loss = row["loss"] - (CORRECTED_TBL_YIELD - row["tbl_yield"])
    is82 = fr["batch"] == BATCH
    return fr.assign(loss=np.where(is82, new_loss, fr["loss"]),
                     lost_tablets=np.where(is82, new_loss / 100 * row["size"], fr["lost_tablets"]))


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    lab = io.laboratory("analysis")
    proc = io.process_summary("analysis")
    fr = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    res: dict[str, object] = {}

    row = fr[fr["batch"] == BATCH].iloc[0]
    res["batch"] = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in
                    ["batch", "code", "strength_mg", "size", "campaign_id", "campaign_pos", "campaign_len", "start_ym",
                     "loss", "startup", "run_waste", "other_tableting", "post_tableting", "tbl_yield", "batch_yield",
                     "counter_yield", "ts_incomplete", "flag_any"]}

    # 1. recorded yield vs press counter
    diff = fr["tbl_yield"] - fr["counter_yield"]
    med = float(diff.median())
    rsd = float(1.4826 * (diff - med).abs().median())
    d82 = float(diff[fr["batch"] == BATCH].iloc[0])
    d_corr = CORRECTED_TBL_YIELD - float(row["counter_yield"])
    res["reconciliation"] = {
        "median_diff_pp": round(med, 3), "robust_sd_pp": round(rsd, 3),
        "batch82_diff_pp": round(d82, 3), "batch82_robust_z": round((d82 - med) / rsd, 1),
        "corrected_diff_pp": round(d_corr, 3), "corrected_robust_z": round((d_corr - med) / rsd, 2),
        "batches_recorded_below_counter_by_2pp": fr.loc[diff < -RECON_THRESHOLD_PP, "batch"].tolist(),
        "batches_abs_diff_gt_2pp": int((diff.abs() > RECON_THRESHOLD_PP).sum()),
        "threshold_in_robust_sd_below_median": round((med + RECON_THRESHOLD_PP) / rsd, 1),
        "threshold_in_robust_sd_above_median": round((RECON_THRESHOLD_PP - med) / rsd, 1),
        "abs_diff_gt_2pp_excluding_ts_incomplete": int(
            ((diff.abs() > RECON_THRESHOLD_PP) & ~fr["ts_incomplete"]).sum()),
        "n_excluding_ts_incomplete": int((diff.notna() & ~fr["ts_incomplete"]).sum()),
        "batches_just_below_threshold": fr.loc[(diff < -1.5) & (diff >= -RECON_THRESHOLD_PP), "batch"].tolist(),
        "n": int(diff.notna().sum()),
    }
    # How much does "one digit fixes it" discriminate? Under a record error, the corrected difference follows the
    # usual difference (density at d_corr). Under a real loss of arbitrary size, substituting the units digit leaves
    # a residual spread evenly over a 1 pp window, density about 1 per pp. Their ratio is the likelihood ratio.
    dens_record = float(norm.pdf((d_corr - med) / rsd) / rsd)
    res["digit_fit_likelihood_ratio"] = {"density_record_error": round(dens_record, 3),
                                         "density_real_loss_approx": 1.0, "ratio": round(dens_record / 1.0, 2)}

    post = lab["tbl_yield"] - lab["batch_yield"]
    res["final_yield_independence"] = {
        "share_post_tableting_negative": round(float((post < 0).mean()), 3),
        "share_post_tableting_exactly_zero": round(float((post.round(6) == 0).mean()), 3),
        "note": "negative net post-tableting loss in many batches suggests batch_yield is not simply derived from "
                "tbl_yield; not conclusive",
    }

    # 2. weight RSD against what min/max allow. For n tablets the sample SD is at most range/2 * sqrt(n/(n-1));
    # n is not recorded, so report n = 20 (typical IPC) and the worst case n = 2 (factor sqrt(2)).
    cap = (lab["tbl_max_weight"] - lab["tbl_min_weight"]) / 2 / ((lab["tbl_max_weight"] + lab["tbl_min_weight"]) / 2)
    cap = cap * 100 * np.sqrt(20 / 19)
    over = lab["tbl_rsd_weight"] > cap + 1e-9
    over_worst = lab["tbl_rsd_weight"] > cap / np.sqrt(20 / 19) * np.sqrt(2) + 1e-9
    r82 = lab.loc[lab["batch"] == BATCH].iloc[0]
    cap82 = float(cap[lab["batch"] == BATCH].iloc[0])
    res["weight_rsd"] = {
        "batch82_rsd": float(r82["tbl_rsd_weight"]), "batch82_cap_from_min_max": round(cap82, 3),
        "median_rsd_all": round(float(lab["tbl_rsd_weight"].median()), 3),
        "cap_assumption": "n = 20 tablets, cap = range/2/mean*100*sqrt(20/19)",
        "batches_rsd_above_cap": int(over.sum()), "n_with_min_max": int(cap.notna().sum()),
        "batches_rsd_above_cap_list": lab.loc[over, "batch"].tolist(),
        "batches_rsd_above_worst_case_cap_n2": lab.loc[over_worst, "batch"].tolist(),
        "batch82_ratio_to_worst_case_cap": round(
            float(r82["tbl_rsd_weight"]) / (cap82 / np.sqrt(20 / 19) * np.sqrt(2)), 2),
        "median_ratio_rsd_to_cap_when_above": round(float((lab.loc[over, "tbl_rsd_weight"] / cap[over]).median()), 2),
        "batch82_ratio_rsd_to_cap": round(float(r82["tbl_rsd_weight"]) / cap82, 2),
    }

    # 3. process summary vs the same product code
    c7 = proc[proc["code"] == row["code"]]
    p82 = proc[proc["batch"] == BATCH].iloc[0]
    prof = {}
    for v in ["tbl_speed_0_duration", "tbl_speed_change", "fom_change", "startup_waste", "SREL_production_max",
              "main_CompForce mean", "Startup_tbl_fill_maxDifference"]:
        prof[v] = {"batch82": round(float(p82[v]), 3), "code_median": round(float(c7[v].median()), 3),
                   "share_of_code_below": round(float((c7[v] < p82[v]).mean()), 2)}
    res["process_profile_vs_code"] = {"n_code_batches": len(c7), "vars": prof}

    # release tests of batch 82 and their percentile within the analysis period
    rel = {}
    for v in ["dissolution_av", "dissolution_min", "impurities_total", "resodual_solvent"]:
        rel[v] = {"batch82": float(r82[v]), "percentile_in_analysis": round(float((lab[v] < r82[v]).mean() * 100), 1),
                  "min": float(lab[v].min()), "max": float(lab[v].max())}
    res["release_tests"] = rel

    # 4. does the project depend on this batch?
    sens = {}
    for name, d in [("all", fr), ("without_82", fr[fr["batch"] != BATCH]),
                    ("82_corrected", _corrected(fr, row))]:
        m = smf.mixedlm("loss ~ first + log_size + C(strength_mg)", d, groups=d["code"]).fit()
        c = analyze.campaigns(d)
        c["long"] = (c["n"] >= 3).astype(int)
        mw = smf.wls("wloss ~ long + log_size + C(strength_mg)", c, weights=c["n"]).fit()
        sens[name] = {"first_effect_pp": round(float(m.params["first"]), 3),
                      "first_ci95": [round(float(v), 3) for v in m.conf_int().loc["first"]],
                      "campaign_len_ge3_effect_pp": round(float(mw.params["long"]), 3),
                      "campaign_len_ge3_p": float(mw.pvalues["long"])}
    res["sensitivity_analyze"] = sens
    w = fr[fr["strength_mg"] == 20]
    lost_corr = (row["loss"] - (CORRECTED_TBL_YIELD - row["tbl_yield"])) / 100 * row["size"]
    res["baseline_20mg_weighted"] = {
        "as_recorded": round(float(w["lost_tablets"].sum() / w["size"].sum() * 100), 3),
        "if_corrected": round(
            float((w["lost_tablets"].sum() - row["lost_tablets"] + lost_corr) / w["size"].sum() * 100), 3),
    }

    (OUT / "batch82_evidence.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))

    # figure: recorded minus counter yield, with batch 82 as recorded and as corrected
    fig, ax = plt.subplots(figsize=(7, 3.4))
    shown = diff[(diff > -10) & (diff < 4)]
    ax.hist(shown, bins=np.arange(-10, 4.01, 0.25), color=plotting.NEUTRAL, edgecolor="white", linewidth=0.8)
    top = ax.get_ylim()[1]
    for x, lab_txt, col, ha in [(d82, f"배치 82 기록값\n{d82:+.2f}%p", plotting.SERIES[7], "left"),
                                (d_corr, f"98.431로 고치면\n{d_corr:+.2f}%p", plotting.SERIES[0], "right")]:
        ax.axvline(x, color=col, linewidth=2)
        ax.text(x + (0.15 if ha == "left" else -0.15), top * 0.97, lab_txt, color=plotting.TEXT, fontsize=8.5,
                va="top", ha=ha)
    ax.set_xlabel("기록 타정 수율 - 계수기 수율 (%p)")
    ax.set_ylabel("배치 수")
    ax.grid(axis="x", visible=False)
    hidden = int(((diff <= -10) | (diff >= 4)).sum())
    ax.set_title(f"배치 82는 기록 수율과 계수기 수율의 차이가 홀로 동떨어져 있다 (분석 기간 {len(shown)}배치)")
    if hidden:
        ax.text(1.0, -0.22, f"범위 밖 {hidden}배치(시계열 누락)는 그리지 않았다", transform=ax.transAxes, ha="right",
                fontsize=7.5, color=plotting.TEXT_2)
    plotting.save(fig, config.FIGURES / "8d_batch82_reconciliation.png")


if __name__ == "__main__":
    main()
