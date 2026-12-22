"""Power of a future check of the main rule (H2), planned after the holdout could not judge it.

The holdout had 2 campaigns shorter than 3 batches (8 needed), so H2 was not judgeable. This script asks how many
short campaigns a follow-up comparison would need, and how long the plant would take to produce them on its own.

Simulation on the analysis period only (no holdout outcome is read):
- a simulated study draws n0 short and N1 compliant campaigns with replacement from the analysis-period pools,
  keeping each pool's strength mix;
- losses are rebuilt so the true effect is exactly delta for any arm sizes: each batch keeps its own residual from a
  fit of loss ~ log size inside its strength x arm cell (scaled by sqrt(n / (n - 2)) for the two fitted
  parameters), on top of the pooled mean structure without the rule (strength intercepts + common log-size slope);
  delta is then added to the short campaigns' side. Residuals centred only within strength, or shifting raw losses,
  let the estimate drift with the arm sizes (rule effect and size slope differ between strengths and arms);
- the estimator is the pre-registered one (improve.h2_effect: loss ~ comply + log size + strength dummies), judged
  one-sided at alpha 0.025 with a campaign-cluster-robust t test (CR1, G-1 df) in place of the campaign bootstrap,
  which would cost 10,000 refits per study. delta = 0 checks the false-positive rate of this shortcut.

Accrual uses campaign lengths from the batch table (no outcome) for both periods.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

from dmaic import analyze, config, improve, io, plotting

OUT = config.REPORTS / "power"
N1 = 50  # compliant campaigns per study (holdout had 55)
N0_GRID = (8, 12, 16, 24, 32, 48, 64, 96, 128)
DELTAS = (0.0, -0.30, -0.44, -0.60, -0.82)  # -0.82: analysis-period estimate; -0.44: its 95% CI bound nearest 0
N_SIM = 2000
ALPHA = 0.025
TARGET = 0.80
CHECK = ((8, 0.0), (24, 0.0), (8, -0.82), (24, -0.82))  # bootstrap cross-check conditions
N_CHECK = 500
N_BOOT_CHECK = 1000


def load() -> pd.DataFrame:
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    f = f.sort_values("batch").reset_index(drop=True)
    f = f.assign(comply=improve.comply_campaign_length(f))
    resid = pd.Series(np.nan, index=f.index)
    for _, g in f.groupby(["strength_mg", "comply"]):
        X = np.column_stack([np.ones(len(g)), np.log(g["size"].to_numpy(float))])
        beta, *_ = np.linalg.lstsq(X, g["loss"].to_numpy(float), rcond=None)
        k = np.linalg.matrix_rank(X)
        resid[g.index] = (g["loss"].to_numpy(float) - X @ beta) * np.sqrt(len(g) / (len(g) - k))
    X, y = improve._design(f, "comply", False)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta[1] = 0.0  # mean structure without the rule
    return f.assign(y0=X @ beta + resid.to_numpy())


def allocate(n: int, mix: pd.Series) -> dict[int, int]:
    """Largest-remainder split of n campaigns over strengths, proportional to ``mix``."""
    raw = mix / mix.sum() * n
    k = np.floor(raw).astype(int)
    for s in (raw - k).sort_values(ascending=False).index[: n - int(k.sum())]:
        k[s] += 1
    return {int(s): int(v) for s, v in k.items()}


class Pools:
    """Per-campaign arrays so one simulated study is a few numpy concatenations."""

    def __init__(self, f: pd.DataFrame) -> None:
        self.strengths = sorted(f["strength_mg"].unique())
        self.camps: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
        for (c, s), g in f.groupby(["comply", "strength_mg"]):
            items = []
            for _, cg in g.groupby("campaign_id"):
                x = np.column_stack(
                    [np.ones(len(cg)), cg["comply"].to_numpy(float), np.log(cg["size"].to_numpy(float))]
                    + [(cg["strength_mg"] == st).to_numpy(float) for st in self.strengths[1:]]
                )
                items.append((x, cg["y0"].to_numpy(float)))
            self.camps[(int(c), int(s))] = items  # type: ignore[call-overload]
        camp = f.groupby("campaign_id").agg(c=("comply", "first"), s=("strength_mg", "first"))
        self.mix = {c: camp[camp["c"] == c]["s"].value_counts().sort_index() for c in (0, 1)}

    def draw(self, rng: np.random.Generator, n0: int, shift: float) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """One simulated study: (design rows, losses, strength) per campaign."""
        out = []
        for c, n in ((0, n0), (1, N1)):
            for s, k in allocate(n, self.mix[c]).items():
                pool = self.camps[(c, s)]
                for i in rng.integers(0, len(pool), k):
                    x, y = pool[i]
                    out.append((x, y + shift if c == 0 else y, s))
        return out

    def study(self, rng: np.random.Generator, n0: int, shift: float) -> tuple[float, float, int] | None:
        return cr1(self.draw(rng, n0, shift))


def cr1(camps: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple[float, float, int] | None:
    """OLS rule coefficient with a campaign-cluster-robust (CR1) standard error."""
    xs, ys, sizes = [c[0] for c in camps], [c[1] for c in camps], [len(c[1]) for c in camps]
    X, y = np.vstack(xs), np.concatenate(ys)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    scores = np.add.reduceat(X * u[:, None], starts, axis=0)  # one row per campaign
    g, n, k = len(sizes), len(y), X.shape[1]
    v = xtx_inv @ (scores.T @ scores) @ xtx_inv * g / (g - 1) * (n - 1) / (n - k)
    return float(b[1]), float(np.sqrt(v[1, 1])), g


def boot_judge(camps: list[tuple[np.ndarray, np.ndarray, int]], rng: np.random.Generator, n_boot: int) -> bool:
    """Pre-registered judgement on one study: strength-stratified campaign bootstrap, 95 % percentile interval,
    pass when its upper end is below 0; more than 5 % rank-deficient replicates means not judgeable (no pass)."""
    by_s: dict[int, list[int]] = {}
    for i, c in enumerate(camps):
        by_s.setdefault(c[2], []).append(i)
    groups = [np.array(v) for v in by_s.values()]
    k = camps[0][0].shape[1]
    est = np.empty(n_boot)
    for r in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        X = np.vstack([camps[i][0] for i in idx])
        y = np.concatenate([camps[i][1] for i in idx])
        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        est[r] = beta[1] if rank == k else np.nan
    if np.isnan(est).mean() > 0.05:
        return False
    return bool(np.nanquantile(est, 0.975) < 0)


def bootstrap_check(pools: Pools, seed: int) -> dict[str, dict[str, float]]:
    """Same simulated studies judged both ways, on a few conditions (the bootstrap is too slow for the grid)."""
    out = {}
    for n0, delta in CHECK:
        rng = np.random.default_rng(seed + n0)
        t_hits = b_hits = 0
        for _ in range(N_CHECK):
            camps = pools.draw(rng, n0, -delta)
            r = cr1(camps)
            if r is not None:
                t_hits += r[0] / r[1] < -t_dist.ppf(1 - ALPHA, r[2] - 1)
            b_hits += boot_judge(camps, rng, N_BOOT_CHECK)
        out[f"n0={n0}, delta={delta}"] = {"cluster_t": round(t_hits / N_CHECK, 3),
                                          "bootstrap": round(b_hits / N_CHECK, 3)}
        print(n0, delta, out[f"n0={n0}, delta={delta}"])
    return out


def power(pools: Pools, n0: int, delta: float, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    shift = -delta  # coefficient = comply - not, so short campaigns carry -delta
    hits, est, failed = 0, [], 0
    for _ in range(N_SIM):
        r = pools.study(rng, n0, shift)
        if r is None:
            failed += 1
            continue
        b, se, g = r
        est.append(b)
        hits += b / se < -t_dist.ppf(1 - ALPHA, g - 1)
    return {"power": round(hits / N_SIM, 3), "mean_estimate": round(float(np.mean(est)), 3),
            "rank_deficient": failed}


def accrual() -> dict[str, object]:
    bt = io.batch_table()
    camp = bt.groupby("campaign_id").agg(n=("batch", "size"), ym=("start_ym", "min"), last=("start_ym", "max"))
    out: dict[str, object] = {}
    for name, sel, months in (("analysis", camp["ym"] < config.HOLDOUT_FROM_YM, 17),
                              ("holdout", camp["ym"] >= config.HOLDOUT_FROM_YM, 13)):
        c = camp[sel]
        last = c["last"].max()
        trunc = (c["last"] == last) & (c["n"] < improve.MIN_LEN)
        short = int(((c["n"] < improve.MIN_LEN) & ~trunc).sum())
        out[name] = {"months": months, "campaigns": int(len(c)), "short_campaigns": short,
                     "short_per_month": round(short / months, 3), "short_share": round(short / len(c), 3)}
    return out


def figure(res: dict[str, Any]) -> None:
    plotting.setup()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    labels = {-0.82: "효과 −0.82%p (분석 기간 추정치)", -0.60: "−0.60%p", -0.44: "−0.44%p (95% 구간 끝)",
              -0.30: "−0.30%p", 0.0: "효과 없음 (오경보율)"}
    colors = {-0.82: plotting.SERIES[0], -0.60: "#7fb0ec", -0.44: plotting.SERIES[1], -0.30: "#f7ad86",
              0.0: plotting.NEUTRAL}
    grid = res["grid"]
    for d in DELTAS:
        p = [grid[str(d)][str(n)]["power"] for n in N0_GRID]
        main = d in (-0.82, -0.44)
        ax.plot(N0_GRID, p, color=colors[d], lw=2.2 if main else 1.4, marker="o", ms=4 if main else 3,
                zorder=3 if main else 2)
        nudge = {-0.82: 0.015, -0.60: -0.035}.get(d, 0.0)  # the two top curves end close together
        ax.text(N0_GRID[-1] * 1.06, p[-1] + nudge, labels[d], va="center", fontsize=8.5,
                color=plotting.TEXT if main else plotting.TEXT_2, weight="bold" if main else "normal")
    ax.axhline(TARGET, color=plotting.TEXT_2, lw=0.8, ls=(0, (4, 3)))
    ax.text(N0_GRID[0] * 1.04, TARGET + 0.02, "검정력 80%", fontsize=8.5, color=plotting.TEXT_2)
    ax.axvline(8, color=plotting.AXIS, lw=0.8)
    ax.text(8.3, 0.97, "사전 등록\n최소 8개", fontsize=8, color=plotting.TEXT_2, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xlim(7, N0_GRID[-1] * 1.03)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(N0_GRID, [str(n) for n in N0_GRID])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(f"짧은 캠페인(3배치 미만) 수, 로그 눈금 · 규칙 준수 캠페인은 {N1}개로 고정")
    ax.set_ylabel("효과를 잡을 확률")
    need = res["needed_n0"]
    acc = res["accrual"]["holdout"]
    years = res["months_to_accrue_at_holdout_rate"]["-0.82"] // 12
    plotting.headline(
        fig,
        f"재검증에는 짧은 캠페인이 {need['-0.82'][1]}개, 보수적으로는 {need['-0.44'][0]}~{need['-0.44'][1]}개 필요하다",
        f"홀드아웃 기간 공장은 짧은 캠페인을 {acc['months']}개월에 {acc['short_campaigns']}개만 만들었다. "
        f"이 속도라면 {need['-0.82'][1]}개를 모으는 데 {years}년이 걸린다",
    )
    plotting.source(fig, f"분석 기간 캠페인을 다시 뽑는 시뮬레이션, 조건마다 {N_SIM:,}회 · "
                         "단측 α 0.025, 캠페인 군집 강건 t 검정")
    plotting.save(fig, config.REPORTS / "figures" / "power_h2_followup.png")


def main() -> None:
    f = load()
    pools = Pools(f)
    grid: dict[str, dict[str, dict[str, float]]] = {}
    for i, d in enumerate(DELTAS):
        grid[str(d)] = {str(n): power(pools, n, d, config.SEED + 100 * i + n) for n in N0_GRID}
        print(d, {n: grid[str(d)][str(n)]["power"] for n in N0_GRID})
    needed: dict[str, list[int]] = {}  # [last grid n below 80 %, first grid n at or above 80 %]
    for d in (-0.82, -0.44):
        ok = [n for n in N0_GRID if grid[str(d)][str(n)]["power"] >= TARGET]
        if not ok:
            raise SystemExit(f"80 % power not reached for delta {d} within the grid; extend N0_GRID")
        i = N0_GRID.index(ok[0])
        needed[str(d)] = [N0_GRID[i - 1] if i else 0, ok[0]]
    res: dict[str, Any] = {
        "note": "Planning only, not verification: draws analysis-period campaigns, so it assumes a follow-up study "
                "looks like 2018-11..2020-03.",
        "estimator": "improve.h2_effect; one-sided alpha 0.025; CR1 campaign-cluster t, G-1 df",
        "n1_compliant": N1, "n_sim": N_SIM,
        "pooled_effect_analysis": round(improve.h2_effect(f), 3),
        "within_strength_effect_analysis": {k: round(v, 3) for k, v in improve.effect_by_strength(f).items()},
        "pools_campaigns": {name: {int(k): int(v) for k, v in pools.mix[c].to_dict().items()}  # type: ignore[call-overload]
                            for name, c in (("short", 0), ("compliant", 1))},
        "grid": grid, "needed_n0": needed, "accrual": accrual(),
        "bootstrap_check": bootstrap_check(pools, config.SEED + 7),
        "bootstrap_check_note": f"{N_CHECK} studies per condition, {N_BOOT_CHECK} bootstrap draws each; "
                                "same studies judged by both methods",
    }
    for period in ("holdout", "analysis"):
        rate = res["accrual"][period]["short_per_month"]
        res[f"months_to_accrue_at_{period}_rate"] = {k: round(v[1] / rate) for k, v in needed.items()}
    # cost of making the short campaigns on purpose, if the analysis estimate is right
    short = f[f["comply"] == 0]
    per_campaign = len(short) / short["campaign_id"].nunique()
    res["deliberate_study_extra_loss_tablets"] = {
        k: round(-float(k) / 100 * v[1] * per_campaign * float(short["size"].mean())) for k, v in needed.items()}
    res["short_campaign_mean_batches"] = round(per_campaign, 2)
    res["short_campaign_mean_batch_size"] = round(float(short["size"].mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("grid", "note", "estimator")},
                     ensure_ascii=False, indent=1))
    figure(res)


if __name__ == "__main__":
    main()
