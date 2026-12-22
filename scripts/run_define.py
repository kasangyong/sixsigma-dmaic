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

    # --- figure 1: Pareto of loss components (top two highlighted, values on bars) ---
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = np.arange(len(par))[::-1]
    top2 = float(par["share"].iloc[:2].sum())
    colors = [plotting.SERIES[0] if i < 2 else plotting.LIGHT for i in range(len(par))]
    ax.barh(y, par["lost_tablets"] / 1e6, color=colors, height=0.62)
    for yi, (_, row) in zip(y, par.iterrows(), strict=True):
        ax.text(row["lost_tablets"] / 1e6 + 0.08, yi, f"{row['lost_tablets'] / 1e6:.2f}백만 정", va="center",
                color=plotting.TEXT, fontsize=10, weight="bold")
        ax.text(row["lost_tablets"] / 1e6 + 0.08, yi - 0.3, f"{row['share']:.0%} · 누적 {row['cum_share']:.0%}",
                va="center", color=plotting.TEXT_2, fontsize=8.5)
    ax.set_yticks(y, par["label"], fontsize=10, color=plotting.TEXT)
    ax.set_xlim(0, par["lost_tablets"].max() / 1e6 * 1.35)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    plotting.headline(fig, f"두 가지가 손실의 {top2:.0%}를 차지한다: {par['label'].iloc[0]}와 {par['label'].iloc[1]}",
                      f"분석 기간 {len(comp)}배치에서 잃은 정제 {lost_total / 1e6:.2f}백만 정을 손실 종류로 나눴다")
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / "define_pareto.png")

    # --- figure 2: components by strength (one small panel per strength, same scale) ---
    strengths = list(by_strength["strength_mg"])
    fig, axes = plt.subplots(1, len(strengths), figsize=(10, 3.2), sharey=True)
    top_by_s = {}
    for ax, (_, row) in zip(axes, by_strength.iterrows(), strict=True):
        s = int(row["strength_mg"])
        vals = [row[f"mean_{c}"] for c in losses.COMPONENTS]
        top_by_s[s] = losses.COMPONENT_LABELS[losses.COMPONENTS[int(np.argmax(vals))]]
        yy = np.arange(len(vals))[::-1]
        ax.barh(yy, vals, color=[plotting.SERIES[i] for i in range(len(vals))], height=0.62)
        for yi, v in zip(yy, vals, strict=True):
            ax.text(max(v, 0) + 0.03, yi, f"{v:.2f}", va="center", fontsize=9, color=plotting.TEXT)
        ax.axvline(0, color=plotting.AXIS, linewidth=0.8)
        ax.set_title(f"{s}mg", color=plotting.STRENGTH_COLOR[s], fontsize=12, pad=20)
        ax.text(0, 1.0, f"{int(row['batches'])}배치 · 평균 손실 {row['mean_loss']:.2f}%", transform=ax.transAxes,
                fontsize=8.5, color=plotting.TEXT_2, va="bottom")
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(min(0, min(vals)) - 0.05, max(by_strength[[f"mean_{c}" for c in losses.COMPONENTS]].max()) * 1.3)
    axes[0].set_yticks(np.arange(len(losses.COMPONENTS))[::-1], [losses.COMPONENT_LABELS[c] for c in losses.COMPONENTS],
                       fontsize=9.5, color=plotting.TEXT)
    big_other = [s for s, lab_ in top_by_s.items() if lab_ == losses.COMPONENT_LABELS["other_tableting"]]
    big_start = [s for s, lab_ in top_by_s.items() if lab_ == losses.COMPONENT_LABELS["startup"]]
    head = "가장 큰 손실 종류가 함량마다 다르다"
    if big_other and big_start:
        head = (f"{'·'.join(f'{s}mg' for s in big_other)}는 미계측 손실이, "
                f"{'·'.join(f'{s}mg' for s in big_start)}는 시동 폐기가 가장 크다")
    plotting.headline(fig, head, "배치 크기 대비 %, 배치 평균 (분석 기간). 네 함량의 가로축 척도가 같다")
    plotting.source(fig, "타정 후 손실은 순값이라 음수가 될 수 있다")
    fig.subplots_adjust(wspace=0.12)
    plotting.save(fig, config.FIGURES / "define_components_by_strength.png")

    # --- figure 3: monthly mean loss, one panel per strength ---
    comp["month"] = pd.to_datetime(comp["start_ym"].astype(str), format="%Y%m")
    all_months = pd.date_range(comp["month"].min(), comp["month"].max(), freq="MS")
    fig, axes = plt.subplots(len(config.STRENGTHS_MG), 1, figsize=(9, 6.4), sharex=True, sharey=True)
    overall = comp.groupby("month")["loss"].mean().reindex(all_months)
    for ax, s in zip(axes, config.STRENGTHS_MG, strict=True):
        grp = comp[comp["strength_mg"] == s].groupby("month")["loss"]
        g = grp.mean().reindex(all_months)  # months without production stay NaN -> line breaks
        n = grp.size().reindex(all_months)
        color = plotting.STRENGTH_COLOR[s]
        ax.plot(overall.index, overall.values, color=plotting.LIGHT, linewidth=1.2, zorder=1)
        ax.plot(g.index, g.values, color=color, linewidth=1.8, zorder=2)
        ax.scatter(g.index, g.values, s=(n.fillna(0) * 5).clip(lower=10), color=color, edgecolor="white",
                   linewidth=0.8, zorder=3)
        ax.text(1.01, 0.5, f"{s}mg", transform=ax.transAxes, color=color, fontsize=11, weight="bold", va="center")
        ax.text(1.01, 0.22, f"{int(n.sum())}배치", transform=ax.transAxes, color=plotting.TEXT_2, fontsize=8.5,
                va="center")
        ax.set_ylabel("손실 %")
    plotting.headline(fig, "함량별 월 평균 손실",
                      f"분석 기간 {n_months}개월. 회색 선은 네 함량을 합친 월 평균, 점 크기는 그 달 배치 수. "
                      "생산이 없는 달은 선을 끊었다")
    plotting.source(fig)
    fig.subplots_adjust(hspace=0.18)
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
