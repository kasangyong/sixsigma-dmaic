"""Holdout: judge H1-H4 exactly as pre-registered in design section 6. Run once, after the unlock file exists.

    python scripts/run_holdout.py --dry-run   # pseudo-holdout = last third of the analysis period; checks code paths
    python scripts/run_holdout.py             # the real holdout (needs docs/phases/holdout_unlock.md)

Everything that is fixed before opening (models, limits, thresholds, bootstrap draws) is read from the analysis-period
artefacts; nothing is refitted on holdout outcomes.
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

from dmaic import analyze, clean, config, control, improve, io, losses, plotting

ALPHA_H2 = 0.025  # one-sided
DEGENERATE_MAX = 0.05
H3_THRESHOLD = 0.0696
H3_MIN_DRIFT_SD = 0.3
H4_TARGET = 0.90
LAC_LIMIT = 17.0


def load_analysis() -> pd.DataFrame:
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    return f.sort_values("batch").reset_index(drop=True)


def load_holdout() -> pd.DataFrame:
    lab = io.laboratory("holdout")
    proc = io.process_summary("holdout")
    comp = losses.decompose(lab, proc, io.read_normalization())
    f = clean.batch_frame(lab, proc, comp, io.batch_table())
    cnt = clean.counter_yield(io.timeseries("holdout"), f)
    f = f.merge(cnt[["batch", "counter_yield", "ts_incomplete", "counter_mismatch", "diff"]], on="batch",
                validate="one_to_one").rename(columns={"diff": "counter_diff"})
    return analyze.add_features(f).sort_values("batch").reset_index(drop=True)


def load_dry(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pseudo-holdout for checking the code: campaigns of the last third of the analysis period (time order)."""
    first_batch = a.groupby("campaign_id")["batch"].min().sort_values()
    cum = a.groupby("campaign_id").size().reindex(first_batch.index).cumsum()
    test_ids = cum.index[cum > len(a) * 2 / 3]
    h = a[a["campaign_id"].isin(test_ids)].copy()
    h["counter_diff"] = h["tbl_yield"] - h["counter_yield"]
    return a[~a["campaign_id"].isin(test_ids)], analyze.add_features(h.drop(columns=["campaign_len"])).reset_index(
        drop=True)


def _ci(x: np.ndarray) -> list[float]:
    x = x[~np.isnan(x)]
    return [round(float(np.quantile(x, 0.025)), 3), round(float(np.quantile(x, 0.975)), 3)]


def boot(f: pd.DataFrame, stat, n: int = config.N_BOOT) -> np.ndarray:  # type: ignore[no-untyped-def]
    return improve.campaign_bootstrap(f, stat, n, config.SEED)


# ---------------------------------------------------------------- H1, H4
def h1_h4(a: pd.DataFrame, h: pd.DataFrame, n_boot: int) -> dict[str, object]:
    with open(config.INTERIM / "h1_model.pkl", "rb") as fh:
        art = pickle.load(fh)
    model, feats, hw = art["model"], art["features"], float(art["half_width_90"])
    base = art["strength_means"]

    def evaluate(d: pd.DataFrame, lot_shift: pd.Series | None = None) -> dict[str, object]:
        if d["campaign_id"].nunique() < 2:
            return {"batches": len(d), "status": "too few campaigns"}
        pred = model.predict(d[feats]) + (0.0 if lot_shift is None else lot_shift.to_numpy())
        d = d.assign(err_m=np.abs(d["loss"] - pred), err_b=np.abs(d["loss"] - d["strength_mg"].map(base)),
                     cover=(np.abs(d["loss"] - pred) <= hw).astype(float))
        diff = d["err_m"].mean() - d["err_b"].mean()
        bd = boot(d, lambda x: float(x["err_m"].mean() - x["err_b"].mean()), n_boot)
        bc = boot(d, lambda x: float(x["cover"].mean()), n_boot)
        ci_d, ci_c = _ci(bd), _ci(bc)
        return {"batches": len(d), "mae_model": round(float(d["err_m"].mean()), 4),
                "mae_baseline": round(float(d["err_b"].mean()), 4), "mae_diff": round(float(diff), 4),
                "mae_diff_ci95": ci_d, "H1_pass": bool(ci_d[1] < 0),
                "coverage": round(float(d["cover"].mean()), 4), "coverage_ci95": ci_c,
                "H4_pass": bool(ci_c[0] <= H4_TARGET <= ci_c[1])}

    out: dict[str, object] = {"half_width_90": round(hw, 3), "main": evaluate(h)}
    sens: dict[str, object] = {}
    sens["excl_ts_incomplete_5pp"] = evaluate(h[~h["ts_incomplete"].astype(bool)])
    sens["excl_counter_diff_gt_2pp"] = evaluate(h[~(h["counter_diff"] > 2)])
    shared = set(a["api_batch"]) & set(h["api_batch"])
    sens["excl_shared_api_lots"] = {"shared_lots": len(shared), **evaluate(h[~h["api_batch"].isin(shared)])}
    # lot effect included: BLUP of the analysis-period out-of-fold residual by API lot, added for shared lots
    oof = np.zeros(len(a))
    for tr, te in GroupKFold(n_splits=5).split(a[feats], a["loss"], a["campaign_id"]):
        oof[te] = clone(model).fit(a[feats].iloc[tr], a["loss"].iloc[tr]).predict(a[feats].iloc[te])
    r = a.assign(res=a["loss"] - oof)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mm = smf.mixedlm("res ~ 1", r, groups=r["api_batch"]).fit()
    blup = {k: float(v.iloc[0]) for k, v in mm.random_effects.items()}
    sens["with_api_lot_effect"] = evaluate(h, h["api_batch"].map(blup).fillna(0.0))
    out["sensitivity"] = sens
    return out


# ---------------------------------------------------------------- H2, H2'
def truncated_ids(h: pd.DataFrame) -> set[str]:
    last_month = h["start_ym"].max()
    c = h.groupby("campaign_id").agg(n=("batch", "size"), last=("start_ym", "max"))
    return set(c.index[(c["last"] == last_month) & (c["n"] < improve.MIN_LEN)])


def judge_h2(d: pd.DataFrame, n_boot: int) -> dict[str, object]:
    j = improve.h2_judge(d)
    if j["status"] != "ok":
        return {**j, "H2": "not_judgeable"}
    b = boot(d, improve.h2_effect, n_boot)
    dropped = float(np.isnan(b).mean())
    ci = _ci(b)
    res = {**j, "effect": round(float(j["effect"]), 3), "ci95": ci,  # type: ignore[arg-type]
           "one_sided_p_boot_ge0": round(float((b[~np.isnan(b)] >= 0).mean()), 4),
           "dropped_degenerate_share": round(dropped, 4)}
    if dropped > DEGENERATE_MAX:
        return {**res, "H2": "not_judgeable", "reason": "degenerate replicates > 5%"}
    return {**res, "H2": "pass" if ci[1] < 0 else "fail"}


def h2_block(a: pd.DataFrame, h: pd.DataFrame, n_boot: int) -> dict[str, object]:
    h = h.assign(comply=improve.comply_campaign_length(h))
    trunc = truncated_ids(h)
    main = h[~h["campaign_id"].isin(trunc)]
    out: dict[str, object] = {"truncated_campaigns_excluded": sorted(trunc), "main": judge_h2(main, n_boot)}
    camp = main.groupby("campaign_id").agg(c=("comply", "first"), s=("strength_mg", "first"))
    out["campaigns_by_strength"] = {int(s): {"comply": int((g["c"] == 1).sum()), "not": int((g["c"] == 0).sum())}
                                    for s, g in camp.groupby("s")}
    out["sensitivity"] = {
        "incl_truncated": judge_h2(h, n_boot),
        "excl_ts_incomplete_5pp": judge_h2(main[~main["ts_incomplete"].astype(bool)], n_boot),
        "excl_counter_diff_gt_2pp": judge_h2(main[~(main["counter_diff"] > 2)], n_boot),
    }

    # H2': expected effect re-weighted with the holdout's implicit strength weights (design section 6)
    npz = np.load(config.REPORTS / "improve" / "effect_by_strength_bootstrap.npz")
    strengths = [int(s) for s in npz["strengths"]]
    point = dict(zip(strengths, npz["point"], strict=True))
    draws = npz["draws"]
    draws = draws[~np.isnan(draws).any(axis=1)]
    w = improve.implicit_strength_weights(main) if out["main"]["status"] == "ok" else {}  # type: ignore[index]
    if w:
        wv = np.array([w.get(s, 0.0) for s in strengths])
        pred = float(sum(w.get(s, 0.0) * point[s] for s in strengths))
        pi = [round(float(np.quantile(draws @ wv, q)), 3) for q in (0.025, 0.975)]
        actual = out["main"].get("effect")  # type: ignore[union-attr]
        out["H2_prime"] = {
            "expected_pooled_analysis": -0.816, "expected_pooled_ci95": [-1.299, -0.438],
            "holdout_implicit_weights": {s: round(v, 3) for s, v in w.items()},
            "predicted_reweighted": round(pred, 3), "predicted_interval95": pi,
            "actual": actual, "difference_actual_minus_predicted": None if actual is None else round(actual - pred, 3),
            "actual_inside_predicted_interval": None if actual is None else bool(pi[0] <= actual <= pi[1]),
            "draws_used": int(len(draws)),
        }
        d = main.assign(inv_n=1 / main["campaign_len"])
        b = boot(d, lambda x: improve.h2_effect(x, rule_col="inv_n"), n_boot)
        out["H2_prime"]["inv_n_holdout"] = {"coef": round(improve.h2_effect(d, rule_col="inv_n"), 3),
                                            "ci95": _ci(b), "analysis": [1.354, [0.683, 2.191]]}
    else:
        out["H2_prime"] = {"status": "not computed: H2 not judgeable"}
    return out


def secondary(a: pd.DataFrame, h: pd.DataFrame, n_boot: int) -> dict[str, object]:
    thr = json.loads((config.REPORTS / "improve" / "improve_results.json").read_text(encoding="utf-8"))["I4_thresholds"]
    cyl = {int(k): v for k, v in thr["cyl_height_median_by_code"].items()}
    lac_ok = (h["lactose_sieve0045"] <= LAC_LIMIT).where(h["lactose_sieve0045"].notna())
    cyl_ok = (h["cyl_height_mean"] >= h["code"].map(cyl)).where(h["cyl_height_mean"].notna() & h["code"].isin(cyl))
    rows: dict[str, dict[str, object]] = {}
    for name, ok in (("R2a", lac_ok), ("R2b", cyl_ok)):
        d = h.assign(comply=improve.comply_by_majority(h, ok)).dropna(subset=["comply"])
        j = improve.h2_judge(d, with_first=True)
        r: dict[str, object] = {**j, "campaigns_tied_or_missing": int(h["campaign_id"].nunique()
                                                                      - d["campaign_id"].nunique())}
        if j["status"] == "ok":
            b = boot(d, lambda x: improve.h2_effect(x, with_first=True), n_boot)
            bb = b[~np.isnan(b)]
            r.update({"effect": round(float(j["effect"]), 3), "ci95": _ci(b),  # type: ignore[arg-type]
                      "p_two_sided": float(min(1.0, 2 * min((bb >= 0).mean(), (bb <= 0).mean()))),
                      "dropped_degenerate_share": round(float(np.isnan(b).mean()), 4)})
            if name == "R2a":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = smf.ols("loss ~ comply + np.log(size) + C(strength_mg) + first", d).fit(
                        cov_type="cluster", cov_kwds={"groups": d["lactose_batch"].astype("category").cat.codes})
                r["lot_cluster_ci95"] = [round(float(v), 3) for v in m.conf_int().loc["comply"]]  # type: ignore[index]
        else:
            r["p_two_sided"] = 1.0  # m = 2 is kept when a rule is not judgeable (design section 6)
        rows[name] = r
    p_holm = multipletests([float(rows[k]["p_two_sided"]) for k in ("R2a", "R2b")], method="holm")[1]  # type: ignore[arg-type]
    for k, p in zip(("R2a", "R2b"), p_holm, strict=True):
        rows[k]["p_holm"] = round(float(p), 4)
        eff = rows[k].get("effect")
        rows[k]["confirmed"] = bool(rows[k]["status"] == "ok" and p < 0.05 and eff is not None and eff < 0)  # type: ignore[operator]
    return rows


# ---------------------------------------------------------------- H3
def h3(a: pd.DataFrame, h: pd.DataFrame) -> dict[str, object]:
    ctl = json.loads((config.REPORTS / "control" / "control_results.json").read_text(encoding="utf-8"))
    L = {int(k): float(v) for k, v in ctl["C2_ewma"]["L_by_strength"].items()}
    ref = {int(s): v for s, v in ctl["C6_component_reference_p2_5_p97_5"].items()}
    lim = control.fit_limits(a, "loss")
    slim = control.fit_limits(a[~a["ts_incomplete"].astype(bool)], "startup")
    rows = []
    per_s: dict[int, dict[str, float]] = {}
    for s, g in h.groupby("strength_mg"):
        s = int(s)
        g = g.sort_values("batch")
        fl = control.signals(g, lim, L, slim)
        z = control.residuals(g, "loss", lim.center) / lim.sigma[s]
        k, n = g["campaign_id"].nunique(), len(g)
        se = float(np.sqrt(lim.tau2[s] / k + lim.sigma_w2[s] / n) / lim.sigma[s])
        per_s[s] = {"batches": n, "campaigns": k, "mean_resid_sd": round(float(z.mean()), 3), "se": round(se, 3),
                    "threshold": round(max(H3_MIN_DRIFT_SD, 2 * se), 3),
                    "B_signals": int(fl["B"].sum())}
        for i in g.index[fl["any"]]:
            row = g.loc[i]
            outside = [c for c in losses.COMPONENTS if not ref[s][c][0] <= row[c] <= ref[s][c][1]]
            rows.append({"batch": int(row["batch"]), "strength_mg": s, "campaign_id": row["campaign_id"],
                         "loss": round(float(row["loss"]), 3), "z": round(float(z.loc[i]), 2),
                         **{ch: bool(fl.loc[i, ch]) for ch in ("A", "B", "C", "D")},
                         "components_outside_ref": ",".join(outside)})
    sig = pd.DataFrame(rows)
    n_all = len(h)
    rate = len(sig) / n_all
    out: dict[str, object] = {
        "threshold_any": H3_THRESHOLD, "batches": n_all, "signal_batches": len(sig),
        "rate_any": round(rate, 4), "H3": "pass" if rate <= H3_THRESHOLD else "fail",
        "rate_by_chart": {ch: round(float(sig[ch].sum()) / n_all, 4) if len(sig) else 0.0 for ch in "ABCD"},
        "by_strength": per_s,
        "traceable_share": round(float((sig["components_outside_ref"] != "").mean()), 3) if len(sig) else None,
    }
    if out["H3"] == "fail":
        b_share = float(sig["B"].mean())
        top = max(per_s, key=lambda s: (per_s[s]["B_signals"], per_s[s]["batches"]))
        drift = abs(per_s[top]["mean_resid_sd"]) > per_s[top]["threshold"]
        all_small = all(abs(v["mean_resid_sd"]) <= v["threshold"] for v in per_s.values())
        if b_share > 0.5 and drift:
            cls = "process level drift"
        elif b_share <= 0.5 and all_small:
            cls = "limits too narrow"
        else:
            cls = "undetermined"
        out["fail_classification"] = {"B_share": round(b_share, 3), "top_B_strength": top, "class": cls}
    out["signals"] = sig.to_dict(orient="records")
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    plotting.setup()
    a_full = load_analysis()
    if args.dry_run:
        a, h = load_dry(a_full)
        out_dir = config.ROOT / "scratch" / "holdout_dry"
        n_boot = 500
    else:
        a, h = a_full, load_holdout()
        out_dir = config.REPORTS / "holdout"
        n_boot = config.N_BOOT
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, object] = {"mode": "dry-run (pseudo-holdout = last third of analysis)" if args.dry_run
                              else "holdout", "batches": len(h), "campaigns": int(h["campaign_id"].nunique()),
                              "by_strength": {int(s): {"batches": len(g), "campaigns": int(g["campaign_id"].nunique())}
                                              for s, g in h.groupby("strength_mg")},
                              "ts_incomplete": int(h["ts_incomplete"].sum())}
    res["H1_H4"] = h1_h4(a, h, n_boot)
    res["H2"] = h2_block(a, h, n_boot)
    res["H2_secondary"] = secondary(a, h, n_boot)
    res["H3"] = h3(a, h)
    (out_dir / "holdout_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                                  encoding="utf-8")
    _figure(res, out_dir)
    summary = {
        "H1": res["H1_H4"]["main"]["H1_pass"], "H4": res["H1_H4"]["main"]["H4_pass"],  # type: ignore[index]
        "H2": res["H2"]["main"].get("H2"), "H2_effect": res["H2"]["main"].get("effect"),  # type: ignore[index, union-attr]
        "H2_prime": res["H2"]["H2_prime"], "H3": res["H3"]["H3"], "H3_rate": res["H3"]["rate_any"],  # type: ignore[index]
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


def _figure(res: dict, out_dir) -> None:  # type: ignore[no-untyped-def]
    hp = res["H2"]["H2_prime"]
    main = res["H2"]["main"]
    if "predicted_reweighted" not in hp or main.get("H2") == "not_judgeable":
        return
    fig, ax = plt.subplots(figsize=(8, 3.2))
    rows = [("예상 (분석 기간, 풀링)", hp["expected_pooled_analysis"], hp["expected_pooled_ci95"], plotting.NEUTRAL),
            ("예상 (홀드아웃 함량 가중치로 재가중)", hp["predicted_reweighted"], hp["predicted_interval95"],
             plotting.SERIES[0]),
            ("실제 (홀드아웃)", main["effect"], main["ci95"], plotting.TEXT)]
    for i, (_, v, ci, col) in enumerate(rows[::-1]):
        ax.plot(ci, [i, i], color=col, linewidth=2.5)
        ax.plot(v, i, "o", color=col, markersize=9)
        ax.text(ci[1] + 0.05, i, f"{v:+.2f}  ({ci[0]:+.2f} ~ {ci[1]:+.2f})", va="center", fontsize=9,
                color=plotting.TEXT)
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.axvline(0, color=plotting.NEUTRAL, linewidth=1)
    ax.set_xlabel("캠페인 3배치 이상의 손실 차이 (%p, 95% 캠페인 부트스트랩)")
    ax.set_title("주 규칙: 예상과 실제 (H2, H2')", loc="left")
    ax.grid(axis="x", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    lo = min(r[2][0] for r in rows) - 0.3
    hi = max(r[2][1] for r in rows) + 1.2
    ax.set_xlim(lo, hi)
    fig.tight_layout()
    target = config.FIGURES if out_dir == config.REPORTS / "holdout" else out_dir
    fig.savefig(target / "holdout_h2_expected_vs_actual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
