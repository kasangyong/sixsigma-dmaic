"""Define phase: loss decomposition, Pareto and COPQ on the analysis period only."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dmaic import config, io, losses, plotting

OUT = config.REPORTS / "define"

# Cost per tablet scenarios (EUR). Order-of-magnitude assumptions for a generic
# film-coated tablet, not sourced from the manufacturer (design section 8).
COST_SCENARIOS = {"low": 0.005, "mid": 0.02, "high": 0.05}


def main() -> None:
    plotting.setup()
    OUT.mkdir(parents=True, exist_ok=True)

    lab = io.laboratory("analysis")
    proc = io.process_summary("analysis")
    norm = io.read_normalization()
    table = io.batch_table().query("period == 'analysis'")

    comp = losses.decompose(lab, proc, norm).merge(table[["batch", "start_ym", "campaign_id"]], on="batch")
    comp.to_csv(OUT / "loss_components.csv", index=False)

    # consistency: components add up to the loss
    resid = (comp[losses.COMPONENTS].sum(axis=1) - comp["loss"]).abs().max()
    assert resid < 1e-9, resid

    par = losses.pareto(comp)
    par.to_csv(OUT / "pareto_overall.csv", index=False)

    by_strength = (
        comp.groupby("strength_mg")
        .apply(
            lambda g: pd.Series(
                {
                    "batches": len(g),
                    "campaigns": g["campaign_id"].nunique(),
                    "mean_loss": g["loss"].mean(),
                    "sd_loss": g["loss"].std(),
                    **{f"mean_{c}": g[c].mean() for c in losses.COMPONENTS},
                    "lost_tablets": g["lost_tablets"].sum(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    by_strength.to_csv(OUT / "loss_by_strength.csv", index=False)

    months = comp["start_ym"].map(lambda ym: (ym // 100) * 12 + ym % 100)
    n_months = int(months.max() - months.min() + 1)
    lost_total = float(comp["lost_tablets"].sum())
    median_batch = float(comp["size"].median())
    copq = {
        "analysis_batches": len(comp),
        "analysis_campaigns": int(comp["campaign_id"].nunique()),
        "months": n_months,
        "first_ym": int(comp["start_ym"].min()),
        "last_ym": int(comp["start_ym"].max()),
        "mean_loss_pct": float(comp["loss"].mean()),
        "size_weighted_loss_pct": float(lost_total / comp["size"].sum() * 100),
        "lost_tablets": lost_total,
        "lost_tablets_per_year": lost_total * 12 / n_months,
        "median_batch_size": median_batch,
        "lost_batch_equivalents_per_year": lost_total * 12 / n_months / median_batch,
        "cost_per_year_eur": {k: lost_total * 12 / n_months * v for k, v in COST_SCENARIOS.items()},
        "cost_per_tablet_eur": COST_SCENARIOS,
    }
    (OUT / "copq.json").write_text(json.dumps(copq, indent=2), encoding="utf-8")

    # --- figure 1: Pareto of loss components (horizontal bars, share labels) ---
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    y = np.arange(len(par))[::-1]
    ax.barh(y, par["lost_tablets"] / 1e6, color=plotting.SERIES[0], height=0.55)
    for yi, (_, row) in zip(y, par.iterrows(), strict=True):
        ax.text(
            row["lost_tablets"] / 1e6,
            yi,
            f"  {row['lost_tablets'] / 1e6:.2f}백만 정 · {row['share']:.0%} (누적 {row['cum_share']:.0%})",
            va="center",
            color=plotting.TEXT,
            fontsize=9,
        )
    ax.set_yticks(y, par["label"])
    ax.set_xlabel("손실 정제 수 (백만 정)")
    ax.set_xlim(0, par["lost_tablets"].max() / 1e6 * 1.75)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"수율 손실 구성 (분석 기간 {len(comp)}배치)")
    plotting.save(fig, config.FIGURES / "define_pareto.png")

    # --- figure 2: components by strength (grouped bars) ---
    fig, ax = plt.subplots(figsize=(8, 3.6))
    strengths = list(by_strength["strength_mg"])
    x = np.arange(len(strengths))
    width = 0.2
    for i, c in enumerate(losses.COMPONENTS):
        vals = by_strength[f"mean_{c}"]
        ax.bar(x + (i - 1.5) * width, vals, width=width * 0.9, color=plotting.SERIES[i],
               label=losses.COMPONENT_LABELS[c])
    ax.axhline(0, color=plotting.NEUTRAL, linewidth=0.8)
    ax.set_xticks(x, [f"{s}mg\n(n={int(n)})" for s, n in zip(strengths, by_strength["batches"], strict=True)])
    ax.set_ylabel("배치 크기 대비 %")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("함량별 손실 구성 (배치 평균)")
    plotting.save(fig, config.FIGURES / "define_components_by_strength.png")

    # --- figure 3: monthly mean loss by strength ---
    fig, ax = plt.subplots(figsize=(8, 3.4))
    comp["month"] = pd.to_datetime(comp["start_ym"].astype(str), format="%Y%m")
    all_months = pd.date_range(comp["month"].min(), comp["month"].max(), freq="MS")
    for s in config.STRENGTHS_MG:
        grp = comp[comp["strength_mg"] == s].groupby("month")["loss"]
        g = grp.mean().reindex(all_months)  # months without production stay NaN -> line breaks
        n = grp.size().reindex(all_months)
        color = plotting.STRENGTH_COLOR[s]
        ax.plot(g.index, g.values, color=color, linewidth=1.6)
        ax.scatter(g.index, g.values, s=(n.fillna(0) * 6).clip(lower=8), color=color,
                   edgecolor="white", linewidth=0.8, zorder=3)
    # legends: strength (colour) and batch count (marker size); empty months break the line
    from matplotlib.lines import Line2D

    strength_handles = [
        Line2D([0], [0], color=plotting.STRENGTH_COLOR[s], linewidth=2, marker="o", markersize=5,
               label=f"{s}mg")
        for s in config.STRENGTHS_MG
    ]
    size_handles = [
        ax.scatter([], [], s=max(n * 6, 8), color=plotting.NEUTRAL, edgecolor="white", label=f"{n}배치")
        for n in (1, 5, 15)
    ]
    leg1 = ax.legend(handles=strength_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="함량")
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="upper left", bbox_to_anchor=(1.01, 0.48), title="점 크기",
              labelspacing=1.2)
    ax.text(0.0, -0.16, "생산이 없는 달은 선을 끊었다", transform=ax.transAxes, color=plotting.TEXT_2,
            fontsize=8)
    ax.set_ylabel("수율 손실 % (월 평균)")
    ax.set_title("월별 평균 수율 손실 (분석 기간)")
    plotting.save(fig, config.FIGURES / "define_monthly_loss.png")

    w = comp["size"] / 100.0
    signs = {
        c: {
            "negative_batches": int((comp[c] < 0).sum()),
            "positive_tablets": float((comp[c].clip(lower=0) * w).sum()),
            "negative_tablets": float((comp[c].clip(upper=0) * w).sum()),
        }
        for c in losses.COMPONENTS
    }
    (OUT / "component_signs.json").write_text(json.dumps(signs, indent=2), encoding="utf-8")
    print(json.dumps(signs, indent=2))
    print(par.to_string())
    print(by_strength.round(3).to_string())
    print(json.dumps(copq, indent=2))


if __name__ == "__main__":
    main()
