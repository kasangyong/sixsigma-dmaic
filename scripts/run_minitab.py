"""Shop-floor style statistical figures (the layout Six Sigma teams get from Minitab), analysis period only.

    python scripts/run_minitab.py

Writes reports/figures/mtb_*.png:
  1 I-MR chart of batch loss (20 mg) with tests 1, 2, 5, 6
  2 process capability report of minimum dissolution of 6 tablets (20 mg) against the stage-1 limit Q+5;
    the specification is NOT public, Q = 75 is assumed (Measure section 7)
  3 Pareto chart of lost tablets by loss component, with the count / percent / cumulative table
  4 boxplot of batch loss by position in the campaign
  5 main effects plot for batch loss
  6 multi-vari chart: strength x first batch
  7 cause-and-effect (fishbone) diagram from the Analyze C&E table, with the evidence level found
  8 normal probability plots with Anderson-Darling: raw loss vs log loss (20 mg)
  9 residual plots (4-in-1) of the H2 regression (loss ~ comply + log size + strength)
 10 I-MR chart of the control-plan statistic (standardised log-loss residual, 20 mg) with the same tests as 1
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import anderson, norm  # noqa: E402

from dmaic import analyze, config, control, improve, losses  # noqa: E402

FIG = config.REPORTS / "figures"
BLUE = "#1f4e9a"  # data symbols and connect lines
RED = "#d62020"  # control limits, failed tests
GREEN = "#1d8a3a"  # centre line
GREY = "#7f7f7f"
BAR = "#5b7fb8"
INK = "#1a1a1a"
NOTE = ("데이터: Žagar & Mihelič (2022) Scientific Data 9:99 · Lek Pharmaceuticals 정제 공정 · "
        "분석 기간 2018-11 ~ 2020-03")


def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Malgun Gothic", "Segoe UI"], "axes.unicode_minus": False, "font.size": 9,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.labelsize": 9,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.0,
        "legend.frameon": True, "legend.edgecolor": "#999999", "legend.fontsize": 8,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.2,
    })


def title(fig: plt.Figure, text: str, y: float = 0.995) -> None:
    fig.suptitle(text, fontsize=13, weight="bold", color=INK, y=y)


def save(fig: plt.Figure, name: str, note: str = "") -> None:
    fig.text(0.01, -0.01, (note + "\n" if note else "") + NOTE, fontsize=7, color=GREY, va="top",
             linespacing=1.4)
    fig.savefig(FIG / f"mtb_{name}.png", facecolor="white")
    plt.close(fig)
    print("saved", name)


def load() -> pd.DataFrame:
    f = analyze.add_features(pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet"))
    return f.sort_values("batch").reset_index(drop=True)


# ------------------------------------------------------------------ 1 I-MR
def tests(x: np.ndarray, cl: float, s: float) -> dict[int, set[int]]:
    """Minitab / Nelson tests 1, 2, 5, 6 on individuals. Returns test -> indices of the points that fail it."""
    z = (x - cl) / s
    out: dict[int, set[int]] = {1: set(), 2: set(), 5: set(), 6: set()}
    out[1] = set(np.flatnonzero(np.abs(z) > 3))
    side = np.sign(z)
    for i in range(8, len(x)):
        if abs(side[i - 8:i + 1].sum()) == 9:
            out[2].add(i)
    for i in range(2, len(x)):
        for sg in (1, -1):
            if (sg * z[i - 2:i + 1] > 2).sum() >= 2 and sg * z[i] > 2:
                out[5].add(i)
    for i in range(4, len(x)):
        for sg in (1, -1):
            if (sg * z[i - 4:i + 1] > 1).sum() >= 4 and sg * z[i] > 1:
                out[6].add(i)
    return out


def _limit_labels(ax: plt.Axes, n: int, vals: list[tuple[str, float, str]]) -> None:
    for lab, v, col in vals:
        ax.axhline(v, color=col, lw=1.0)
        shown = 0.0 if abs(v) < 1e-9 else v
        ax.text(n + n * 0.01, v, f"{lab}={shown:.3g}", color=INK, fontsize=8, va="center", ha="left")


def imr(f: pd.DataFrame) -> None:
    g = f[f["strength_mg"] == 20].sort_values(["start_ym", "batch"])
    imr_chart(g["loss"].to_numpy(), "손실(%)의 I-MR 관리도: 20mg", "개별값 (손실 %)", "1_imr_20mg",
              "원자료(변환 없음). 관리 계획의 관리도는 로그 손실의 표준화 잔차를 쓴다(그림 10)")


def imr_chart(x: np.ndarray, head: str, ylab: str, name: str, extra: str) -> None:
    n = len(x)
    mr = np.abs(np.diff(x))
    mrbar = mr.mean()
    s = mrbar / 1.128
    cl = x.mean()
    ucl, lcl = cl + 3 * s, cl - 3 * s
    fails = tests(x, cl, s)
    idx = np.arange(1, n + 1)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"hspace": 0.12})
    a1.plot(idx, x, color=BLUE, marker="o", ms=3.2, lw=0.8)
    bad = sorted(set().union(*fails.values()))
    a1.plot(idx[bad], x[bad], ls="none", marker="s", ms=4.5, color=RED)
    for i in bad:
        nums = ",".join(str(t) for t in (1, 2, 5, 6) if i in fails[t])
        a1.text(idx[i], x[i] + 0.012 * np.ptp(x), nums, color=RED, fontsize=7.5, ha="center", va="bottom")
    _limit_labels(a1, n, [("UCL", ucl, RED), ("X̄", cl, GREEN), ("LCL", lcl, RED)])
    a1.set_ylabel(ylab)

    a2.plot(idx[1:], mr, color=BLUE, marker="o", ms=3.2, lw=0.8)
    mr_ucl = 3.267 * mrbar
    out = np.flatnonzero(mr > mr_ucl)
    a2.plot(idx[1:][out], mr[out], ls="none", marker="s", ms=4.5, color=RED)
    for j in out.tolist():
        a2.text(idx[1:][j], mr[j] + 0.012 * np.ptp(mr), "1", color=RED, fontsize=7.5, ha="center", va="bottom")
    _limit_labels(a2, n, [("UCL", mr_ucl, RED), ("M̄R", mrbar, GREEN), ("LCL", 0.0, RED)])
    a2.set_ylabel("이동 범위")
    a2.set_xlabel("관측치 (20mg 배치, 시간순)")
    a2.set_xlim(0, n + 1)
    fig.subplots_adjust(top=0.86)
    title(fig, head, y=0.98)
    summary = (f"검정 실패: 검정 1 {len(fails[1])}점, 검정 2 {len(fails[2])}점, 검정 5 {len(fails[5])}점, "
               f"검정 6 {len(fails[6])}점 (점 옆 숫자 = 실패한 검정 번호)")
    fig.text(0.5, 0.915, summary, ha="center", fontsize=8.5, color=INK)
    save(fig, name, "검정 1: 3σ 밖 1점 · 2: 중심선 한쪽 9점 연속 · 5: 3점 중 2점이 2σ 밖 · "
                    "6: 5점 중 4점이 1σ 밖. " + extra)


# ------------------------------------------------------------------ 2 capability
LSL = 80.0  # stage-1 limit Q+5 with Q = 75 assumed; the dataset does not publish specifications


def capability(f: pd.DataFrame) -> None:
    g = f[(f["strength_mg"] == 20) & f["dissolution_min"].notna()].sort_values(["start_ym", "batch"])
    x = g["dissolution_min"].to_numpy()
    n, mean = len(x), x.mean()
    s_within = np.abs(np.diff(x)).mean() / 1.128
    s_overall = x.std(ddof=1)
    cpk = (mean - LSL) / (3 * s_within)
    ppk = (mean - LSL) / (3 * s_overall)
    ppm_obs = (x < LSL).mean() * 1e6
    ppm_w = norm.cdf((LSL - mean) / s_within) * 1e6
    ppm_o = norm.cdf((LSL - mean) / s_overall) * 1e6

    fig = plt.figure(figsize=(10.5, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    lo, hi = min(LSL, x.min()) - 3, x.max() + 3
    ax.hist(x, bins=np.arange(np.floor(lo), np.ceil(hi) + 1, 1.0).tolist(), color=BAR, edgecolor="white", lw=0.6,
            density=True)
    xs = np.linspace(lo, hi, 400)
    ax.plot(xs, norm.pdf(xs, mean, s_within), color=RED, lw=1.6, label="군내")
    ax.plot(xs, norm.pdf(xs, mean, s_overall), color=INK, lw=1.4, ls="--", label="전체")
    ax.axvline(LSL, color=RED, lw=1.2, ls=(0, (6, 3)))
    ax.text(LSL, ax.get_ylim()[1] * 0.98, "LSL = Q+5 (Q=75 가정) ", color=RED, fontsize=8.5, va="top", ha="right")
    ax.set_xlim(lo, hi)
    ax.set_yticks([])
    ax.set_xlabel("용출률: 정제 6개 중 최솟값 (%)")
    ax.legend(loc="upper right", title="", fontsize=8)

    t = fig.add_subplot(gs[1])
    t.axis("off")
    blocks = [
        ("공정 데이터", [("LSL (가정)", f"{LSL:g}"), ("목표값", "*"), ("USL", "*"), ("표본 평균", f"{mean:.3f}"),
                     ("표본 N", f"{n}"), ("표준 편차(전체)", f"{s_overall:.4f}"),
                     ("표준 편차(군내)", f"{s_within:.4f}")]),
        ("전체 공정 능력", [("Pp", "*"), ("PPL", f"{ppk:.2f}"), ("PPU", "*"), ("Ppk", f"{ppk:.2f}")]),
        ("잠재적(군내) 공정 능력", [("Cp", "*"), ("CPL", f"{cpk:.2f}"), ("CPU", "*"), ("Cpk", f"{cpk:.2f}")]),
        ("성능 (PPM < LSL)", [("관측", f"{ppm_obs:,.0f}"), ("기대 전체", f"{ppm_o:,.1f}"),
                             ("기대 군내", f"{ppm_w:,.1f}")]),
    ]
    y = 1.0
    for head, rows in blocks:
        t.text(0.02, y, head, fontsize=9, weight="bold", transform=t.transAxes, va="top")
        y -= 0.055
        for k, v in rows:
            t.text(0.06, y, k, fontsize=8.5, transform=t.transAxes, va="top")
            t.text(0.95, y, v, fontsize=8.5, transform=t.transAxes, va="top", ha="right")
            y -= 0.045
        y -= 0.03
    t.add_patch(plt.Rectangle((0, y + 0.01), 1, 1.02 - y, transform=t.transAxes, fill=False, ec="#999999", lw=0.8))
    title(fig, "용출률(6개 중 최솟값)의 공정 능력 보고서: 20mg", y=1.0)
    verdict = "여유가 작다" if ppk < 1.0 else ("여유가 빠듯하다" if ppk < 1.33 else "여유가 있다")
    fig.text(0.5, 0.935, f"Cpk {cpk:.2f}, Ppk {ppk:.2f}: 1단계 판정 하한 Q+5에 대해 {verdict}. "
                         "규격은 공개되지 않아 Q = 75를 가정했다", ha="center", fontsize=8.5, color=INK)
    save(fig, "2_capability_dissolution",
         f"LSL {LSL:g}% = Q+5, Q = 75는 가정값이다(데이터에 규격 없음). "
         "최솟값의 분포라 개별 정제 기준 1.33과 바로 비교하지 않는다. "
         "군내 표준편차 = M̄R / 1.128 (부분군 크기 1)")


# ------------------------------------------------------------------ 3 Pareto
def pareto(f: pd.DataFrame) -> None:
    tab = pd.Series({losses.COMPONENT_LABELS[c]: float((f[c] * f["size"]).sum() / 100.0) for c in losses.COMPONENTS})
    tab = tab.clip(lower=0).sort_values(ascending=False)
    pct = tab / tab.sum() * 100
    cum = pct.cumsum()

    fig = plt.figure(figsize=(9.5, 6))
    ax = fig.add_axes((0.1, 0.3, 0.8, 0.58))
    xs = np.arange(len(tab))
    ax.bar(xs, tab / 1e4, color=BAR, width=0.95, edgecolor="#2b3f63", lw=0.6)
    ax.set_ylim(0, tab.sum() / 1e4)
    ax.set_ylabel("손실 정제 수 (만 정)")
    ax.set_xticks(xs, [""] * len(xs))
    ax2 = ax.twinx()
    ax2.plot(xs, cum, color=RED, marker="o", ms=5, lw=1.3)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("백분율 (%)")
    ax.set_xlim(-0.5, len(xs) - 0.5)

    rows = [("구성 요소", list(tab.index)), ("손실 (만 정)", [f"{v / 1e4:,.0f}" for v in tab]),
            ("백분율", [f"{v:.1f}" for v in pct]), ("누적 %", [f"{v:.1f}" for v in cum])]
    for r, (lab, vals) in enumerate(rows):
        yy = 0.255 - r * 0.045
        fig.text(0.095, yy, lab, ha="right", fontsize=8.5, weight="bold" if r == 0 else "normal")
        for i, v in enumerate(vals):
            fig.text(0.1 + 0.8 * (i + 0.5) / len(xs), yy, v, ha="center", fontsize=8.5)
    title(fig, "손실 정제 수의 파레토 차트", y=0.98)
    fig.text(0.5, 0.925, f"상위 두 항목이 {cum.iloc[1]:.0f}%를 차지한다 · 분석 기간 {len(f)}배치 합계 "
                         f"{tab.sum() / 1e4:,.0f}만 정", ha="center", fontsize=8.5)
    save(fig, "3_pareto")


# ------------------------------------------------------------------ 4 boxplot
def boxplot(f: pd.DataFrame) -> None:
    pos = f["campaign_pos"].clip(upper=5)
    groups = [f.loc[pos == p, "loss"].to_numpy() for p in range(1, 6)]
    labels = ["1\n(첫 배치)", "2", "3", "4", "5 이상"]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.boxplot(groups, positions=range(1, 6), widths=0.55, patch_artist=True,
               boxprops={"facecolor": "#c9d6ea", "edgecolor": "#2b3f63"},
               medianprops={"color": "#2b3f63", "lw": 1.2}, whiskerprops={"color": "#2b3f63"},
               capprops={"color": "#2b3f63"},
               flierprops={"marker": "*", "markersize": 6, "markeredgecolor": "#2b3f63", "markerfacecolor": "#2b3f63"})
    means = [g.mean() for g in groups]
    ax.plot(range(1, 6), means, color=RED, marker="P", ms=8, lw=1.2, mfc="white", mew=1.4)
    for i, (m, g) in enumerate(zip(means, groups, strict=True), start=1):
        ax.text(i + 0.31, m + 0.25, f"평균 {m:.2f}\nN={len(g)}", fontsize=7.8, va="bottom", color=INK)
    ax.set_xticks(range(1, 6), labels)
    ax.set_xlabel("캠페인 안 배치 위치")
    ax.set_ylabel("배치 손실 (%)")
    ax.set_ylim(0, min(max(g.max() for g in groups) * 1.05, 12))
    title(fig, "배치 손실의 상자 그림: 캠페인 안 위치별", y=0.985)
    fig.text(0.5, 0.925, f"첫 배치 평균 {means[0]:.2f}% · 이후 배치 평균 {np.mean(np.concatenate(groups[1:])):.2f}% · "
                         "빨간 십자 = 평균, * = 이상치", ha="center", fontsize=8.5)
    save(fig, "4_boxplot_position", "세로축 12% 이상은 잘랐다(배치 82 등). 함량을 보정하지 않은 원자료")


# ------------------------------------------------------------------ 5 main effects
HEAD = {"첫배치": "캠페인 첫 배치", "캠페인길이": "캠페인 길이", "함량": "함량", "주말": "주말 걸침"}


def main_effects(f: pd.DataFrame) -> None:
    d = f.assign(
        첫배치=np.where(f["first"] == 1, "첫 배치", "이후"),
        함량=f["strength_mg"].astype(int).astype(str) + "mg",
        캠페인길이=np.where(f["campaign_len"] >= 3, "3 이상", "3 미만"),
        주말=np.where(f["weekend"] == 1, "걸침", "안 걸침"),
    )
    factors = [("첫배치", ["이후", "첫 배치"]), ("캠페인길이", ["3 미만", "3 이상"]),
               ("함량", ["5mg", "10mg", "20mg", "40mg"]), ("주말", ["안 걸침", "걸침"])]
    grand = d["loss"].mean()
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.4), sharey=True, gridspec_kw={"wspace": 0.0})
    for ax, (fac, order) in zip(axes, factors, strict=True):
        m = d.groupby(fac)["loss"].mean().reindex(order)
        ax.plot(range(len(order)), m.to_numpy(), color=BLUE, marker="o", ms=5, lw=1.3)
        ax.axhline(grand, color=GREY, ls="--", lw=0.9)
        ax.set_xticks(range(len(order)), order)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_title(HEAD[fac], fontsize=9, color=INK, pad=4, backgroundcolor="#e6e6e6")
    axes[0].set_ylabel("평균 손실 (%)")
    fig.subplots_adjust(top=0.78)
    title(fig, "배치 손실의 주효과도", y=0.99)
    fig.text(0.5, 0.9, f"데이터 평균. 점선 = 전체 평균 {grand:.2f}%", ha="center", fontsize=8.5)
    save(fig, "5_main_effects", "요인끼리 보정하지 않은 단순 평균이다. 보정된 효과는 Analyze의 회귀 결과를 본다")


# ------------------------------------------------------------------ 6 multi-vari
def multivari(f: pd.DataFrame) -> None:
    strengths = [5, 10, 20, 40]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    rng = np.random.default_rng(1)
    centers = []
    for i, s in enumerate(strengths):
        g = f[f["strength_mg"] == s]
        pts = []
        for j, (fv, col) in enumerate(((0, BLUE), (1, RED))):
            y = g.loc[g["first"] == fv, "loss"].to_numpy()
            x0 = i * 3 + j
            ax.scatter(x0 + rng.uniform(-0.12, 0.12, len(y)), y, s=7, color="#b5b5b5", lw=0, zorder=1)
            ax.plot(x0, y.mean(), marker="o", ms=8, color=col, zorder=3)
            pts.append((x0, y.mean()))
        ax.plot(*zip(*pts, strict=True), color=INK, lw=1.0, zorder=2)
        centers.append((i * 3 + 0.5, g["loss"].mean()))
    ax.plot(*zip(*centers, strict=True), color=GREEN, marker="D", ms=6, lw=1.2, zorder=4)
    ax.set_xticks([i * 3 + j for i in range(4) for j in range(2)], ["이후", "첫"] * 4)
    for i, s in enumerate(strengths):
        ax.text(i * 3 + 0.5, -0.12, f"{s}mg", transform=ax.get_xaxis_transform(), ha="center", fontsize=9.5,
                weight="bold")
    ax.set_ylim(0, 8)
    ax.set_ylabel("배치 손실 (%)")
    ax.plot([], [], "o", color=BLUE, label="이후 배치 평균")
    ax.plot([], [], "o", color=RED, label="첫 배치 평균")
    ax.plot([], [], "D-", color=GREEN, label="함량 평균")
    ax.legend(loc="upper right")
    title(fig, "배치 손실의 다중 변동 차트: 함량 × 첫 배치", y=0.985)
    fig.text(0.5, 0.925, "모든 함량에서 첫 배치 평균이 더 높다. 함량 간 차이보다 함량 안 첫 배치 차이가 크다",
             ha="center", fontsize=8.5)
    save(fig, "6_multivari", "회색 점 = 배치. 세로축 8% 이상은 잘랐다")


# ------------------------------------------------------------------ 7 fishbone
BONES = {
    "방법 (Method)": [("캠페인 첫 배치의 추가 손실", "확인"), ("시동 충전 깊이 조정 폭", "연관"),
                    ("생산 중 정지·재시동", "연관"), ("주말에 걸친 생산", "연관")],
    "설비 (Machine)": [("본압 변동", "연관"), ("실린더 높이 설정", "가설"), ("속도·압력 설정값", "근거 없음")],
    "원료 (Material)": [("유당 0.045mm 체 잔류", "가설"), ("전분 pH", "약한 가설"), ("API·SMCC 속성", "근거 없음")],
    "측정 (Measurement)": [("계수기에 안 잡히는 손실", "확인"), ("수율 기록 불일치 (배치 82)", "확인")],
    "사람 (Man)": [("작업자·교대", "데이터 없음")],
    "환경 (Environment)": [("온습도", "데이터 없음")],
}
LEVEL_COLOR = {"확인": RED, "연관": "#d97a00", "가설": BLUE, "약한 가설": BLUE, "근거 없음": GREY, "데이터 없음": GREY}


def fishbone() -> None:
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    spine_y = 3.2
    ax.annotate("", xy=(10.15, spine_y), xytext=(0.4, spine_y),
                arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": INK, "mutation_scale": 18})
    ax.text(10.25, spine_y, "배치\n수율 손실", fontsize=13, weight="bold", va="center", ha="left",
            bbox={"boxstyle": "square,pad=0.5", "fc": "white", "ec": INK, "lw": 1.4})
    names = list(BONES)
    for k, name in enumerate(names):
        top = k < 3
        xb = 1.4 + (k % 3) * 3.0  # where the bone meets the spine, offset to the right
        x_end, y_end = xb + 1.5, spine_y
        x_start, y_start = xb, spine_y + (2.45 if top else -2.45)
        ax.plot([x_start, x_end], [y_start, y_end], color=INK, lw=1.4)
        ax.text(x_start, y_start + (0.18 if top else -0.18), name, fontsize=10.5, weight="bold", ha="center",
                va="bottom" if top else "top", bbox={"boxstyle": "square,pad=0.3", "fc": "#e6e6e6", "ec": "#999999"})
        for j, (cause, level) in enumerate(BONES[name]):
            frac = (j + 1) / (len(BONES[name]) + 1)
            xc = x_start + (x_end - x_start) * frac
            yc = y_start + (y_end - y_start) * frac
            ax.plot([xc - 0.55, xc], [yc, yc], color=INK, lw=0.8)
            ax.text(xc - 0.6, yc + 0.04, cause, fontsize=8.6, ha="right", va="bottom")
            ax.text(xc - 0.6, yc - 0.04, f"[{level}]", fontsize=7.6, ha="right", va="top", color=LEVEL_COLOR[level],
                    weight="bold" if level == "확인" else "normal")
    title(fig, "배치 수율 손실의 특성 요인도", y=0.98)
    fig.text(0.5, 0.925, "[ ] 안은 이 데이터에서 확인한 증거 수준 (Analyze 2~3절): "
                         "확인 > 연관 > 가설 > 근거 없음 · 데이터 없음", ha="center", fontsize=8.5)
    save(fig, "7_fishbone")


# ------------------------------------------------------------------ 8 probability plot
PCT_TICKS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]


def ad_test(x: np.ndarray) -> tuple[float, float]:
    """Anderson-Darling statistic for normality and its p-value (D'Agostino & Stephens adjustment)."""
    a2 = float(anderson(x, dist="norm").statistic)
    n = len(x)
    a = a2 * (1 + 0.75 / n + 2.25 / n**2)
    if a >= 0.6:
        p = np.exp(1.2937 - 5.709 * a + 0.0186 * a**2)
    elif a >= 0.34:
        p = np.exp(0.9177 - 4.279 * a - 1.38 * a**2)
    elif a >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a - 59.938 * a**2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a - 223.73 * a**2)
    return a2, float(p)


def probplot(ax: plt.Axes, x: np.ndarray, xlab: str) -> None:
    x = np.sort(x)
    n = len(x)
    q = norm.ppf((np.arange(1, n + 1) - 0.3) / (n + 0.4))  # median ranks, as Minitab
    mu, sd = x.mean(), x.std(ddof=1)
    ax.plot(x, q, ls="none", marker="o", ms=3.5, color=BLUE, mfc="none", mew=0.9)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, (xs - mu) / sd, color=RED, lw=1.2)
    ax.set_yticks(norm.ppf(np.array(PCT_TICKS) / 100), [str(v) for v in PCT_TICKS])
    ax.set_ylim(norm.ppf(0.003), norm.ppf(0.997))
    ax.grid(True, color="#e0e0e0", lw=0.6)
    ax.set_ylabel("백분율")
    ax.set_xlabel(xlab)
    a2, p = ad_test(x)
    rows = [("평균", f"{mu:.3f}"), ("표준 편차", f"{sd:.3f}"), ("N", f"{n}"), ("AD", f"{a2:.3f}"),
            ("P-값", "<0.005" if p < 0.005 else f"{p:.3f}")]
    x0, x1, y0, step = 0.66, 0.96, 0.06, 0.055
    ax.add_patch(plt.Rectangle((x0 - 0.02, y0 - 0.025), x1 - x0 + 0.04, step * len(rows) + 0.02,
                               transform=ax.transAxes, fc="white", ec="#999999", lw=0.8, zorder=4))
    for k, (lab, v) in enumerate(reversed(rows)):
        yy = y0 + k * step
        ax.text(x0, yy, lab, transform=ax.transAxes, fontsize=8.5, va="bottom", zorder=5)
        ax.text(x1, yy, v, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="right", zorder=5)


def probability(f: pd.DataFrame) -> None:
    g = f[f["strength_mg"] == 20]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"wspace": 0.22})
    probplot(a1, g["loss"].to_numpy(), "손실 (%)")
    a1.set_title("원자료", fontsize=10, color=INK)
    probplot(a2, control.log_value(g["loss"]).to_numpy(), "log 손실")
    a2.set_title("로그 변환", fontsize=10, color=INK)
    fig.subplots_adjust(top=0.82)
    title(fig, "손실의 정규 확률도: 20mg", y=0.99)
    _, p_raw = ad_test(g["loss"].to_numpy())
    _, p_log = ad_test(control.log_value(g["loss"]).to_numpy())
    fig.text(0.5, 0.905, f"원자료는 정규성이 강하게 기각된다(P {'<0.005' if p_raw < 0.005 else f'{p_raw:.3f}'}). "
                         f"로그 변환 뒤 P = {'<0.005' if p_log < 0.005 else f'{p_log:.3f}'}. "
                         "관리 계획이 로그 손실을 쓰는 이유다", ha="center", fontsize=8.5)
    save(fig, "8_probability_20mg", "Anderson-Darling 검정, 귀무가설 = 정규분포. 빨간 선 = 정규분포 적합선")


# ------------------------------------------------------------------ 9 residual 4-in-1
def residual_plots(f: pd.DataFrame) -> None:
    d = f.assign(comply=improve.comply_campaign_length(f)).sort_values(["start_ym", "batch"])
    X, y = improve._design(d, "comply", False)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ beta
    r = y - fit
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), gridspec_kw={"hspace": 0.38, "wspace": 0.22})
    probplot(axes[0, 0], r, "잔차")
    axes[0, 0].set_title("정규 확률도", fontsize=10, color=INK)
    ax = axes[0, 1]
    ax.plot(fit, r, ls="none", marker="o", ms=3.2, color=BLUE, mfc="none", mew=0.8)
    ax.axhline(0, color=GREY, lw=0.9, ls="--")
    ax.set_xlabel("적합치")
    ax.set_ylabel("잔차")
    ax.set_title("적합치 대 잔차", fontsize=10, color=INK)
    ax = axes[1, 0]
    ax.hist(r, bins=40, color=BAR, edgecolor="white", lw=0.5)
    ax.set_xlabel("잔차")
    ax.set_ylabel("빈도")
    ax.set_title("히스토그램", fontsize=10, color=INK)
    ax = axes[1, 1]
    ax.plot(np.arange(1, len(r) + 1), r, color=BLUE, marker="o", ms=2.5, lw=0.6)
    ax.axhline(0, color=GREY, lw=0.9, ls="--")
    ax.set_xlabel("관측치 순서 (시간순)")
    ax.set_ylabel("잔차")
    ax.set_title("순서 대 잔차", fontsize=10, color=INK)
    fig.subplots_adjust(top=0.86)
    title(fig, "손실의 잔차 그림: 개선 규칙 회귀식", y=0.99)
    fig.text(0.5, 0.925, "잔차가 오른쪽으로 긴 꼬리를 가진다(정규 아님). 그래서 신뢰구간은 정규 가정 대신 "
                         "캠페인 부트스트랩으로 구했다", ha="center", fontsize=8.5)
    save(fig, "9_residuals_h2", f"손실 ~ 캠페인 길이 ≥ 3 + log(배치 크기) + 함량, 분석 기간 {len(d)}배치")


# ------------------------------------------------------------------ 10 I-MR of the control statistic
def imr_control(f: pd.DataFrame) -> None:
    lim = control.fit_limits(f)
    g = f[f["strength_mg"] == 20].sort_values(["start_ym", "batch"])
    z = (control.residuals(g, "loss", lim.center) / lim.sigma[20]).to_numpy()
    imr_chart(z, "관리 계획 통계량의 I-MR 관리도: 20mg", "표준화 로그 손실 잔차", "10_imr_control_20mg",
              "통계량 = (log 손실 − 함량·첫 배치 평균) / 함량별 표준편차. 그림 1과 같은 데이터")


def main() -> None:
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    f = load()
    imr(f)
    capability(f)
    pareto(f)
    boxplot(f)
    main_effects(f)
    multivari(f)
    fishbone()
    probability(f)
    residual_plots(f)
    imr_control(f)


if __name__ == "__main__":
    main()
