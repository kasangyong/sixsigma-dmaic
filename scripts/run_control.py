"""Control: chart limits from the analysis period, chart performance by campaign-resampling simulation, and the
numeric H3 criterion. Uses the analysis period only (the holdout stays locked; only its published per-strength
campaign and batch counts from design section 4 are used).

C1  limits (charts A-D), phase-I signals, sensitivity without the two recording-error batches (14, 301)
C2  EWMA limit L calibrated per strength to an in-control ARL of 370 batches on resampled campaign sequences
C3  H3 range: two-stage bootstrap (limits re-estimated on a resample of the analysis campaigns, then applied to an
    independent holdout-like draw matched on per-strength campaign and batch counts)
C3b check of the C3 method on a time split of the analysis period (first 2/3 -> last 1/3)
C4  detection delay after a sustained shift (loss charts A-C, start-up chart D), with a no-shift baseline
C5  leading indicator: share of batches in campaigns of >= 3 batches, 3-month moving
C6  reference percentiles of the loss components, for tracing holdout signals
C7  residual by campaign length (the residual does not adjust for it)
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dmaic import analyze, config, control, improve, losses, plotting

OUT = config.REPORTS / "control"
# design section 4: holdout campaigns and batches per strength (counts only, no outcomes)
HOLDOUT = {5: (3, 23), 10: (12, 91), 20: (33, 237), 40: (10, 33)}
MATCH_TOL = 0.15  # holdout-like draws keep the batch count within +-15% of the target
SHIFTS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)  # in residual SD units, log scale
N_SIM = 10_000
N_SIM_CHECK = 2_000
CHARTS = ("A", "B", "C", "D")
RECORD_ERRORS = (14, 301)  # loss <= 0, recording-error candidates (Measure 4)

Limits = tuple[control.ChartLimits, control.ChartLimits]


def fit_both(f: pd.DataFrame) -> Limits:
    return control.fit_limits(f, "loss"), control.fit_limits(f[~f["ts_incomplete"].astype(bool)], "startup")


def pool(f: pd.DataFrame) -> dict[int, list[pd.DataFrame]]:
    return control.campaign_pool(f)


def raw_arrays(p: dict[int, list[pd.DataFrame]]) -> dict[int, list[dict[str, np.ndarray]]]:
    """Per campaign: log loss, log start-up, first flag, usable flag. Limits are applied later."""
    return {s: [{"y": control.log_value(c["loss"]).to_numpy(), "ys": control.log_value(c["startup"]).to_numpy(),
                 "first": c["first"].to_numpy(int), "ok": ~c["ts_incomplete"].astype(bool).to_numpy()}
                for c in camps] for s, camps in p.items()}


def standardise(parts: list[dict[str, np.ndarray]], s: int, lim: Limits) -> tuple[np.ndarray, ...]:
    ll, sl = lim
    y = np.concatenate([q["y"] for q in parts])
    ys = np.concatenate([q["ys"] for q in parts])
    first = np.concatenate([q["first"] for q in parts])
    c = np.where(first == 1, ll.center[(s, 1)], ll.center[(s, 0)])
    cs = np.where(first == 1, sl.center[(s, 1)], sl.center[(s, 0)])
    run = np.repeat(np.arange(len(parts)), [len(q["y"]) for q in parts])
    return ((y - c) / ll.sigma[s], (ys - cs) / sl.sigma[s], np.concatenate([q["ok"] for q in parts]), run)


def long_draw(camps: list, min_len: int, rng: np.random.Generator) -> list:
    out, n = [], 0
    while n < min_len:
        q = camps[int(rng.integers(0, len(camps)))]
        out.append(q)
        n += len(q["y"])
    return out


def matched_index(lengths: np.ndarray, k: int, target: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` draws of ``k`` campaigns (with replacement) whose total batches are within MATCH_TOL of ``target``."""
    keep: list[np.ndarray] = []
    got = 0
    while got < n:
        idx = rng.integers(0, len(lengths), size=(200_000, k))
        tot = lengths[idx].sum(axis=1)
        ok = idx[np.abs(tot - target) <= MATCH_TOL * target]
        keep.append(ok)
        got += len(ok)
    return np.vstack(keep)[:n]


def calibrate(arr: dict[int, list], lim: Limits, rng: np.random.Generator) -> dict[int, float]:
    L = {}
    for s, camps in arr.items():
        seqs = [standardise(long_draw(camps, 3000, rng), s, lim)[0] for _ in range(400)]
        L[s] = control.calibrate_ewma_L(seqs, target_arl=370.0)
    return L


def holdout_like_rates(
    p: dict[int, list[pd.DataFrame]], lim: Limits, L: dict[int, float], comp: dict[int, tuple[int, int]],
    n_sim: int, rng: np.random.Generator, two_stage: bool, matched: bool = True,
) -> dict[str, np.ndarray]:
    """Per-batch signal rate in ``n_sim`` holdout-like draws. With ``two_stage`` the limits are re-estimated in
    every replicate on a resample of the campaigns in ``p`` (same size per strength), so the range also carries the
    estimation error of the limits. L stays fixed (re-calibrating it per replicate is too slow; noted in the doc)."""
    arr = raw_arrays(p)
    lengths = {s: np.array([len(q["y"]) for q in arr[s]]) for s in arr}
    draws = {s: (matched_index(lengths[s], k, b, n_sim, rng) if matched
                 else rng.integers(0, len(arr[s]), size=(n_sim, k))) for s, (k, b) in comp.items()}
    keys = (*CHARTS, "any", "any_ABC")
    counts = {ch: np.zeros(n_sim) for ch in keys}
    nb = np.zeros(n_sim)
    for r in range(n_sim):
        lr = lim
        if two_stage:
            frames = [p[s][i] for s in p for i in rng.integers(0, len(p[s]), size=len(p[s]))]
            # a resampled campaign can appear twice: give each copy its own id for the variance components
            boot = pd.concat([c.assign(campaign_id=f"b{j}") for j, c in enumerate(frames)], ignore_index=True)
            lr = fit_both(boot)
        for s in comp:
            z, zs, ok, run = standardise([arr[s][i] for i in draws[s][r]], s, lr)
            fl = control.chart_flags(z, run, s, lr[0], L, zs, ok)
            for ch in CHARTS:
                counts[ch][r] += fl[ch].sum()
            counts["any"][r] += fl["any"].sum()
            counts["any_ABC"][r] += (fl["A"] | fl["B"] | fl["C"]).sum()
            nb[r] += len(z)
    return {ch: v / nb for ch, v in counts.items()} | {"batches": nb}


def rates_summary(rates: dict[str, np.ndarray]) -> dict[str, object]:
    return {
        "batches_median": float(np.median(rates["batches"])),
        "rate_mean": {ch: round(float(v.mean()), 4) for ch, v in rates.items() if ch != "batches"},
        "rate_p97_5": {ch: round(float(np.quantile(v, 0.975)), 4) for ch, v in rates.items() if ch != "batches"},
    }


def observed_rates(f: pd.DataFrame, lim: Limits, L: dict[int, float]) -> dict[str, float]:
    tot = {ch: 0.0 for ch in (*CHARTS, "any", "any_ABC")}
    for _, g in f.groupby("strength_mg"):
        fl = control.signals(g.sort_values("batch"), lim[0], L, lim[1])
        for ch in CHARTS:
            tot[ch] += fl[ch].sum()
        tot["any"] += fl["any"].sum()
        tot["any_ABC"] += (fl["A"] | fl["B"] | fl["C"]).sum()
    return {ch: round(v / len(f), 4) for ch, v in tot.items()}


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    f = f.sort_values("batch").reset_index(drop=True)
    rng = np.random.default_rng(config.SEED)
    res: dict[str, object] = {}

    # ---------------- C1 limits + C2 per-strength L ----------------
    lim = fit_both(f)
    p = pool(f)
    arr = raw_arrays(p)
    L = calibrate(arr, lim, rng)
    L_single = control.calibrate_ewma_L(
        [standardise(long_draw(arr[s], 3000, rng), s, lim)[0] for s in arr for _ in range(200)], target_arl=370.0)
    iid = [np.random.default_rng(config.SEED + i).normal(size=3000) for i in range(800)]
    L_iid = control.calibrate_ewma_L(iid, target_arl=370.0)

    phase1 = []
    for s in sorted(arr):
        g = f[f["strength_mg"] == s]
        fl = control.signals(g, lim[0], L, lim[1])
        for ch in CHARTS:
            phase1 += [{"strength_mg": s, "chart": ch, "batch": int(b)} for b in g.loc[fl[ch], "batch"]]
    p1 = pd.DataFrame(phase1)
    p1.to_csv(OUT / "phase1_signals.csv", index=False)

    lim_clean = fit_both(f[~f["batch"].isin(RECORD_ERRORS)])
    ll = lim[0]
    res["C1_limits"] = {
        "log_floor_pct": control.LOG_FLOOR,
        "center_log": {f"{s}mg_first{k}": round(v, 4) for (s, k), v in ll.center.items()},
        "sigma_log_resid": {s: round(v, 4) for s, v in ll.sigma.items()},
        "tau2": {s: round(v, 4) for s, v in ll.tau2.items()},
        "sigma_w2": {s: round(v, 4) for s, v in ll.sigma_w2.items()},
        "startup_center_log": {f"{s}mg_first{k}": round(v, 4) for (s, k), v in lim[1].center.items()},
        "startup_sigma_log_resid": {s: round(v, 4) for s, v in lim[1].sigma.items()},
        "startup_excluded_ts_incomplete": int(f["ts_incomplete"].sum()),
        "phase1_signals_by_chart": {ch: int((p1["chart"] == ch).sum()) for ch in CHARTS},
        "phase1_signal_batches": {ch: sorted(p1.loc[p1["chart"] == ch, "batch"].tolist()) for ch in CHARTS},
        "batch82_z": round(float(control.residuals(f[f["batch"] == 82], "loss", ll.center).iloc[0] / ll.sigma[20]), 2),
        "sensitivity_without_14_301": {
            "sigma_log_resid": {s: round(v, 4) for s, v in lim_clean[0].sigma.items()},
            "phase1_rate_with_clean_limits": observed_rates(f, lim_clean, L),
            "phase1_rate_with_main_limits": observed_rates(f, lim, L),
        },
    }
    res["C2_ewma"] = {
        "lambda": control.LAMBDA, "L_by_strength": {s: round(v, 3) for s, v in L.items()},
        "L_single_pooled_previous": round(L_single, 3), "L_if_iid_normal": round(L_iid, 3),
        "note": "zero-state ARL0 = 370 batches per strength, 400 resampled sequences of 3000 batches each",
    }

    # ---------------- C3 H3 range: two-stage, matched composition ----------------
    two = holdout_like_rates(p, lim, L, HOLDOUT, N_SIM, rng, two_stage=True)
    one = holdout_like_rates(p, lim, L, HOLDOUT, N_SIM, rng, two_stage=False)
    one_unmatched = holdout_like_rates(p, lim, L, HOLDOUT, N_SIM, rng, two_stage=False, matched=False)
    res["C3_h3_range"] = {
        "composition": {s: {"campaigns": k, "batches": b} for s, (k, b) in HOLDOUT.items()},
        "match_tolerance": MATCH_TOL, "n_sim": N_SIM,
        "two_stage_matched (H3)": rates_summary(two),
        "one_stage_matched": rates_summary(one),
        "one_stage_campaign_count_only (previous)": rates_summary(one_unmatched),
        "H3_threshold_any": round(float(np.quantile(two["any"], 0.975)), 4),
    }

    # ---------------- C3b time-split check of the method ----------------
    first_batch = f.groupby("campaign_id")["batch"].min().sort_values()
    cum = f.groupby("campaign_id").size().reindex(first_batch.index).cumsum()
    train_ids = cum.index[cum <= len(f) * 2 / 3]
    tr, te = f[f["campaign_id"].isin(train_ids)], f[~f["campaign_id"].isin(train_ids)]
    lim_tr = fit_both(tr)
    p_tr = pool(tr)
    L_tr = calibrate(raw_arrays(p_tr), lim_tr, rng)
    comp_te = {int(s): (int(g["campaign_id"].nunique()), len(g)) for s, g in te.groupby("strength_mg")}
    chk = holdout_like_rates(p_tr, lim_tr, L_tr, comp_te, N_SIM_CHECK, rng, two_stage=True)
    obs = observed_rates(te, lim_tr, L_tr)
    sig_te = []
    for s, g in te.groupby("strength_mg"):
        fl = control.signals(g.sort_values("batch"), lim_tr[0], L_tr, lim_tr[1])
        sig_te += [{"strength_mg": int(s), "chart": ch, "batch": int(b)}
                   for ch in CHARTS for b in g.loc[fl[ch], "batch"]]
    st = pd.DataFrame(sig_te)
    res["C3b_time_split_check"] = {
        "train": {"batches": len(tr), "campaigns": int(tr["campaign_id"].nunique()),
                  "last_month": int(tr["start_ym"].max())},
        "test": {"batches": len(te), "composition": comp_te, "first_month": int(te["start_ym"].min())},
        "L_train": {s: round(v, 3) for s, v in L_tr.items()},
        "method_threshold_any_p97_5": round(float(np.quantile(chk["any"], 0.975)), 4),
        "method_rate_p97_5": rates_summary(chk)["rate_p97_5"],
        "observed_rate_test": obs,
        "passes_own_threshold": bool(obs["any"] <= float(np.quantile(chk["any"], 0.975))),
        "test_signals_by_strength_chart": st.groupby(["strength_mg", "chart"]).size().rename("n")
        .reset_index().to_dict(orient="records") if len(st) else [],
        "mean_log_loss_resid_test_by_strength": {
            int(s): round(float(control.residuals(g, "loss", lim_tr[0].center).mean() / lim_tr[0].sigma[int(s)]), 3)
            for s, g in te.groupby("strength_mg")},
    }

    # ---------------- C4 detection delay ----------------
    reps = {s: 50 * k for s, (k, _) in HOLDOUT.items()}
    horizon = 150
    rows = []
    for target in ("loss", "startup"):
        for d in SHIFTS:
            if target == "startup" and d == 0.0:
                continue
            delays: dict[str, list[float]] = {ch: [] for ch in (*CHARTS, "any_ABC", "any")}
            for s, nrep in reps.items():
                for _ in range(nrep):
                    w = long_draw(arr[s], 100, rng)
                    q = long_draw(arr[s], horizon, rng)
                    z, zs, ok, run = standardise(w + q, s, lim)
                    start = sum(len(c["y"]) for c in w)
                    if target == "loss":
                        z = z.copy()
                        z[start:] += d
                    else:
                        zs = zs.copy()
                        zs[start:] += d
                    fl = control.chart_flags(z, run, s, lim[0], L, zs, ok)
                    fl["any_ABC"] = fl["A"] | fl["B"] | fl["C"]
                    for ch in delays:
                        delays[ch].append(control.detection_delay(fl[ch], start))
            for ch, v in delays.items():
                a = np.array(v)
                rows.append({"target": target, "shift_sd": d, "chart": ch, "median_delay": float(np.median(a)),
                             "p_within_10": round(float((a <= 10).mean()), 3),
                             "p_within_30": round(float((a <= 30).mean()), 3),
                             "p_within_150": round(float(np.isfinite(a).mean()), 3)})
    delay = pd.DataFrame(rows)
    delay.to_csv(OUT / "shift_detection.csv", index=False)
    mean_loss = f.groupby("strength_mg")["loss"].mean()
    res["C4_shift_detection"] = {
        "horizon_batches": horizon, "reps_per_shift": sum(reps.values()),
        "shift_1sd_in_pp_at_mean_loss": {int(s): round(float(mean_loss[s] * (np.exp(ll.sigma[s]) - 1)), 3)
                                         for s in ll.sigma},
        "table": delay.to_dict(orient="records"),
    }

    # ---------------- C5 compliance indicator ----------------
    f["comply"] = improve.comply_campaign_length(f)
    m = f.groupby("start_ym").agg(n=("batch", "size"), c=("comply", "sum"))
    roll = m["c"].rolling(3).sum() / m["n"].rolling(3).sum()
    res["C5_compliance_indicator"] = {
        "definition": "share of batches in campaigns of >= 3 batches; 3-month moving (pooled batches)",
        "analysis_overall": round(float(f["comply"].mean()), 3),
        "monthly": {int(k): round(float(v), 3) for k, v in (m["c"] / m["n"]).items()},
        "rolling3": {int(k): round(float(v), 3) for k, v in roll.dropna().items()},
        "rolling3_min": round(float(roll.min()), 3),
    }

    # ---------------- C6 reference percentiles ----------------
    res["C6_component_reference_p2_5_p97_5"] = {
        int(s): {c: [round(float(g[c].quantile(0.025)), 3), round(float(g[c].quantile(0.975)), 3)]
                 for c in losses.COMPONENTS} for s, g in f.groupby("strength_mg")}

    # ---------------- C7 residual by campaign length ----------------
    z_all = control.residuals(f, "loss", ll.center) / f["strength_mg"].map(ll.sigma)
    bucket = pd.cut(f["campaign_len"], [0, 2, 5, 8, 100], labels=["1-2", "3-5", "6-8", "9+"])
    res["C7_resid_by_campaign_length"] = {str(k): {"mean_z": round(float(v.mean()), 3), "batches": int(len(v))}
                                         for k, v in z_all.groupby(bucket, observed=True)}

    (OUT / "control_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    _figures(f, lim, L, delay)
    keys = ("C2_ewma", "C3_h3_range", "C3b_time_split_check", "C7_resid_by_campaign_length")
    print(json.dumps({k: res[k] for k in keys}, ensure_ascii=False, indent=1, default=str))


def _figures(f: pd.DataFrame, lim: Limits, L: dict[int, float], delay: pd.DataFrame) -> None:
    s = 20
    g = f[f["strength_mg"] == s]
    z = (control.residuals(g, "loss", lim[0].center) / lim[0].sigma[s]).to_numpy()
    fl = control.signals(g, lim[0], L, lim[1])
    x = np.arange(len(g))
    col = plotting.STRENGTH_COLOR[s]
    red = plotting.SERIES[7]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    ax = axes[0]
    ax.plot(x, z, color=col, linewidth=1.1, marker="o", markersize=3, markeredgewidth=0)
    for h_ in (control.K_SIGMA, -control.K_SIGMA):
        ax.axhline(h_, color=plotting.NEUTRAL, linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(1.005, control.K_SIGMA, f"+{control.K_SIGMA:g}σ", transform=ax.get_yaxis_transform(), fontsize=8,
            color=plotting.TEXT_2, va="center")
    ax.axhline(0, color=plotting.AXIS, linewidth=0.8)
    ax.scatter(x[fl["A"]], z[fl["A"]], s=60, color=red, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_ylabel("표준화 잔차")
    ax.text(0, 1.03, "A  배치 I 관리도", transform=ax.transAxes, fontsize=11, weight="bold", color=plotting.TEXT)
    ax = axes[1]
    e = control.ewma(z)
    h = control.ewma_limit(L[s])
    ax.plot(x, e, color=col, linewidth=1.6)
    for v in (h, -h):
        ax.axhline(v, color=plotting.NEUTRAL, linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(1.005, h, f"한계 {h:.2f}", transform=ax.get_yaxis_transform(), fontsize=8, color=plotting.TEXT_2,
            va="center")
    ax.axhline(0, color=plotting.AXIS, linewidth=0.8)
    ax.scatter(x[fl["B"]], e[fl["B"]], s=30, color=red, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_ylabel("EWMA")
    ax.text(0, 1.03, f"B  EWMA (λ = {control.LAMBDA}, L = {L[s]:.2f})", transform=ax.transAxes, fontsize=11,
            weight="bold", color=plotting.TEXT)
    ax.set_xlabel("20mg 배치 순서 (분석 기간, 시간순)")
    plotting.headline(fig, f"20mg 분석 기간: 배치 관리도 신호 {int(fl['A'].sum())}개, EWMA 신호 {int(fl['B'].sum())}개",
                      "한계는 분석 기간으로 고정했다. 빨간 점이 신호다")
    plotting.source(fig)
    fig.subplots_adjust(hspace=0.3)
    plotting.save(fig, config.FIGURES / "control_chart_20mg.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    names = {"A": "A 배치 I 관리도", "B": "B EWMA", "C": "C 캠페인 관리도", "any_ABC": "A·B·C 중 하나"}
    end = {}
    for i, ch in enumerate(("A", "B", "C", "any_ABC")):
        d = delay[(delay["target"] == "loss") & (delay["chart"] == ch)].sort_values("shift_sd")
        c_ = plotting.TEXT if ch == "any_ABC" else plotting.SERIES[i]
        ax.plot(d["shift_sd"], d["p_within_10"], marker="o", color=c_, linewidth=2.6 if ch == "any_ABC" else 1.6,
                markersize=5, markeredgecolor="white", markeredgewidth=0.8)
        end[ch] = (float(d["shift_sd"].iloc[-1]), float(d["p_within_10"].iloc[-1]), c_)
    ys = sorted(end, key=lambda k: end[k][1])
    placed: list[float] = []
    for ch in ys:
        xe, ye, c_ = end[ch]
        y_txt = max(ye, placed[-1] + 0.07) if placed else ye
        placed.append(y_txt)
        ax.text(xe + 0.08, y_txt, names[ch], color=c_, fontsize=9, va="center",
                weight="bold" if ch == "any_ABC" else "normal")
    any_ = delay[(delay["target"] == "loss") & (delay["chart"] == "any_ABC")].set_index("shift_sd")["p_within_10"]
    ax.set_xlabel("지속 이동 크기 (로그 손실 잔차 SD 단위, 0 = 이동 없음)")
    ax.set_ylabel("10배치 안에 신호가 날 확률")
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(-0.1, float(any_.index.max()) + 0.9)
    plotting.headline(fig, f"손실이 1.5σ 옮겨 가면 10배치 안에 {any_.get(1.5, float('nan')):.0%} 확률로 잡는다",
                      "캠페인 재표집 시뮬레이션. 이동이 없을 때(0σ) 신호가 날 확률은 "
                      f"{any_.get(0.0, float('nan')):.0%}다")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "control_shift_detection.png")


if __name__ == "__main__":
    main()
