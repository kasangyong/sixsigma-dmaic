"""Build the static dashboard data (site/data.json) from the committed result files.

    python scripts/build_dashboard.py

Only aggregates already published in reports/ go into the dashboard; no batch-level rows (the source data carry no
explicit licence). Figures shown as images are copied from reports/figures/.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
SITE = ROOT / "site"
IMAGES = ("mtb_10_imr_control_20mg.png", "mtb_2_capability_dissolution.png", "mtb_7_fishbone.png")


def _json(rel: str) -> Any:
    return json.loads((REP / rel).read_text(encoding="utf-8"))


def _r(x: float, n: int = 3) -> float:
    return round(float(x), n)


def build() -> dict[str, Any]:
    copq = _json("define/copq.json")
    sigma = _json("measure/sigma_level.json")
    measure = _json("measure/measure_results.json")
    ana = _json("analyze/analyze_results.json")
    imp = _json("improve/improve_results.json")
    hold = _json("holdout/holdout_results.json")
    power = _json("power/power_results.json")

    pareto = pd.read_csv(REP / "define/pareto_overall.csv")
    by_strength = pd.read_csv(REP / "define/loss_by_strength.csv")
    position = pd.read_csv(REP / "analyze/loss_by_campaign_position.csv")
    len_first = pd.read_csv(REP / "analyze/loss_by_campaign_length_and_first.csv")
    sig_rows = {str(r["strength_mg"]): r for r in sigma["by_strength"]}
    first_by_s = ana["A1_first_batch_effect_by_strength"]
    target = measure["target_standardised"]

    strengths = []
    for _, r in by_strength.iterrows():
        s = str(int(r["strength_mg"]))
        strengths.append(
            {
                "strength": f"{s}mg",
                "batches": int(r["batches"]),
                "campaigns": int(r["campaigns"]),
                "mean_loss": _r(r["mean_loss"]),
                "components": {
                    "startup": _r(r["mean_startup"]),
                    "run_waste": _r(r["mean_run_waste"]),
                    "other_tableting": _r(r["mean_other_tableting"]),
                    "post_tableting": _r(r["mean_post_tableting"]),
                },
                "weighted_loss": _r(sig_rows[s]["loss_pct"]),
                "goal": _r(target["goal_by_strength_pct"][s]),
                "dpmo": round(sig_rows[s]["dpmo"]),
                "sigma_level": _r(sig_rows[s]["sigma_level_short_term"], 2),
                "first_effect": _r(first_by_s[s]["first_effect_pp"]),
                "first_ci": [_r(v) for v in first_by_s[s]["ci95"]],
            }
        )

    merge = imp["I3_merge_scenario"]["3"]["main_total_first_effect"]
    h14 = hold["H1_H4"]["main"]
    h2 = hold["H2"]["main"]
    h3 = hold["H3"]
    grid = {d: {n: v["power"] for n, v in row.items()} for d, row in power["grid"].items()}

    return {
        "meta": {
            "source": "Žagar & Mihelič (2022) Scientific Data 9:99",
            "period": f"{str(copq['first_ym'])[:4]}-{str(copq['first_ym'])[4:]} ~ "
            f"{str(copq['last_ym'])[:4]}-{str(copq['last_ym'])[4:]}",
            "batches": copq["analysis_batches"],
            "campaigns": copq["analysis_campaigns"],
            "months": copq["months"],
            "holdout_batches": hold["batches"],
            "holdout_campaigns": hold["campaigns"],
        },
        "kpi": {
            "loss": _r(target["baseline_standardised_pct"], 2),
            "goal": _r(target["goal_standardised_pct"], 2),
            "dpmo": round(sigma["by_strength"][-1]["dpmo"]),
            "sigma_level": _r(sigma["by_strength"][-1]["sigma_level_short_term"], 2),
            "lost_per_year": round(copq["lost_tablets_per_year"]),
            "cost_per_year_eur": {k: round(v) for k, v in copq["cost_per_year_eur"].items()},
            "first_effect": _r(ana["A1_first_effect_code_fe_campaign_cluster"]["first_effect_pp"], 2),
            "first_ci": [_r(v, 2) for v in ana["A1_first_effect_code_fe_campaign_cluster"]["ci95"]],
        },
        "pareto": [
            {
                "label": r["label"],
                "share": _r(r["share"] * 100, 1),
                "cum": _r(r["cum_share"] * 100, 1),
                "tablets": round(r["lost_tablets"]),
            }
            for _, r in pareto.iterrows()
        ],
        "strengths": strengths,
        "position": [
            {"pos": ("6+" if int(r["pos_c"]) == 6 else str(int(r["pos_c"]))), "loss": _r(r["loss"]), "n": int(r["n"])}
            for _, r in position.iterrows()
        ],
        "len_first": [
            {
                "len": str(r["len_b"]),
                "first": bool(r["first"]),
                "median": _r(r["median"]),
                "q1": _r(r["q1"]),
                "q3": _r(r["q3"]),
                "n": int(r["n"]),
            }
            for _, r in len_first.iterrows()
        ],
        "improve": {
            "rule": "캠페인 3배치 이상",
            "effect": _r(imp["I1_main_rule"]["expected_effect_pp"], 2),
            "effect_ci": [_r(v, 2) for v in imp["I1_main_rule"]["ci95_campaign_bootstrap"]],
            "merge_saved_per_year": round(merge["saved_tablets_per_year"]),
            "merge_loss_after": _r(merge["standardised_loss_after_pct"], 2),
            "merge_gap_closed": _r(merge["share_of_gap_to_goal_closed"], 2),
        },
        "holdout": {
            "H1": {
                "pass": h14["H1_pass"],
                "mae_model": h14["mae_model"],
                "mae_baseline": h14["mae_baseline"],
                "diff": h14["mae_diff"],
                "diff_ci": h14["mae_diff_ci95"],
            },
            "H2": {"status": h2["status"], "comply": h2["campaigns_comply"], "not": h2["campaigns_not"]},
            "H3": {
                "pass": h3["H3"] == "pass",
                "rate": h3["rate_any"],
                "threshold": h3["threshold_any"],
                "signals": h3["signal_batches"],
                "batches": h3["batches"],
                "traceable": h3["traceable_share"],
            },
            "H4": {
                "pass": h14["H4_pass"],
                "coverage": h14["coverage"],
                "coverage_ci": h14["coverage_ci95"],
                "half_width": hold["H1_H4"]["half_width_90"],
            },
        },
        "power": {
            "grid": grid,
            "needed_n0": power["needed_n0"],
            "months_holdout_rate": power["months_to_accrue_at_holdout_rate"],
            "months_analysis_rate": power["months_to_accrue_at_analysis_rate"],
            "short_per_month": {k: v["short_per_month"] for k, v in power["accrual"].items()},
        },
    }


def measured_extras() -> dict[str, Any]:
    """Aggregates for the Measure / Control tabs that live in other result files."""
    measure = _json("measure/measure_results.json")
    control = _json("control/control_results.json")
    hold = _json("holdout/holdout_results.json")
    cap = pd.read_csv(REP / "measure/dissolution_capability.csv")
    cap = cap[(cap["Q"] == 75) & cap["criterion"].str.startswith("S1")]
    phase1 = pd.read_csv(REP / "control/phase1_signals.csv")
    comp = control["C5_compliance_indicator"]
    return {
        "msa": {f"{k}mg": _r(v, 3) for k, v in measure["msa_proxy"]["grr_like_ratio"].items()},
        "yield_agreement": {
            "within_1pp": _r(measure["yield_agreement"]["share_within_1pp"], 3),
            "abs_gt_5pp": measure["yield_agreement"]["n_abs_gt_5pp"],
        },
        "capability": [
            {
                "strength": f"{int(r['strength_mg'])}mg",
                "mean": _r(r["mean"], 1),
                "sd": _r(r["sd"], 2),
                "lsl": _r(r["lsl"], 0),
                "ppl": _r(r["ppl_normal"], 2),
                "below_obs": _r(r["frac_below_observed"] * 100, 1),
            }
            for _, r in cap.iterrows()
        ],
        "capability_20mg_cpk": 0.47,
        "phase1_signals": phase1.groupby("chart")["batch"].apply(lambda s: [int(b) for b in s]).to_dict(),
        "compliance": {"overall": comp["analysis_overall"], "rolling3": comp["rolling3"], "monthly": comp["monthly"]},
        "h3_by_chart": hold["H3"]["rate_by_chart"],
        "h3_signals": [
            {k: s[k] for k in ("batch", "strength_mg", "campaign_id", "loss", "z", "A", "B", "C", "D")}
            for s in hold["H3"]["signals"]
        ],
        "ewma_L": control["C2_ewma"]["L_by_strength"],
    }


# Tables written in the phase documents, carried over as written (source doc in "src").
CURATED: dict[str, Any] = {
    "charter": {
        "src": "docs/phases/define.md 1절",
        "rows": [
            ["과제명", "정제 타정 공정 배치 수율 손실 감소"],
            ["문제 기술", "17개월 동안 배치 수율 손실이 배치 크기 가중 1.62%, 1,004만 정(연 709만 정)이었다"],
            ["비즈니스 영향", "연 709만 정 손실, 정제 단가 가정에 따라 연 약 3.5만~35만 유로"],
            ["목표", "함량 구성 표준화 손실 1.62% → 1.48% (시동 폐기 격차 절반, Measure 8절). 홀드아웃 전 고정"],
            ["범위", "원료 입고 시험 → 혼합 → 타정, 전 함량(5/10/20/40mg), 제품코드 25개"],
            ["제외", "코팅 공정 내부, 포장, 출하 시험 절차, 배치 크기 등 허가 사항 변경"],
            ["주 Y", "배치 수율 손실 100 − batch_yield (%)"],
            ["보조 Y · 감시", "용출(Ppl), 총 불순물 / 경도, 두께, 중량 RSD"],
            ["제약", "실제 공정을 바꿀 수 없어, 개선 효과는 시간 홀드아웃(384배치)으로 검증"],
            ["팀 (가상)", "챔피언 생산 부서장 · BB 본인 · 공정 엔지니어 · QA · QC"],
        ],
    },
    "voc": {
        "src": "docs/phases/define.md 4절",
        "head": ["목소리", "요구", "CTQ", "측정"],
        "rows": [
            ["경영", "원가 절감, 생산 능력", "배치 수율 손실", "100 − batch_yield, 손실 정제 수"],
            ["환자", "약효가 일정해야 한다", "용출", "dissolution_min (Ppl)"],
            ["환자 · 규제", "안전해야 한다", "불순물, 잔류 용매", "impurities_total"],
            ["규제 (GMP)", "허가 조건 안에서 생산", "등록 범위", "변경관리 대상 여부"],
            ["생산", "안정적인 공정", "중량 편차, 경도", "tbl_rsd_weight, 경도"],
        ],
    },
    "sipoc": {
        "src": "docs/phases/define.md 5절",
        "head": ["Supplier", "Input", "Process", "Output", "Customer"],
        "rows": [
            ["API 공급사", "API (로트 238개)", "1. 원료 입고 시험", "적합 판정 원료", "생산"],
            ["부형제 공급사", "SMCC, 유당, 전분", "2. 칭량·혼합", "타정용 혼합물", "타정"],
            ["생산 계획", "제품코드, 배치 크기, 캠페인 구성", "3. 타정 (시동 → 생산)", "나정, 폐기 정제", "코팅"],
            ["설비", "타정기 설정(속도, 압력, 충전 깊이)", "4. 코팅", "필름코팅정", "포장, QC"],
            ["QC", "시험 방법", "5. 출하 시험", "시험 성적", "QA, 환자"],
        ],
        "note": "과제 범위는 1~3단계. 4단계는 타정 후 손실(6%)로만 본다",
    },
    "xy": {
        "src": "docs/phases/analyze.md 3절",
        "head": ["X", "조작 가능", "총 손실 효과", "증거 수준"],
        "rows": [
            ["캠페인 첫 배치", "계획으로 빈도만", "+1.0%p (p ≈ 1e-23)", "확인"],
            ["캠페인 길이 ≥ 3", "예 (계획)", "−0.82%p (p = 0.0001)", "확인"],
            ["정지 시간", "아니오 (결과)", "+0.27/SD (Holm 0.04)", "연관"],
            ["본압 표준편차", "아니오 (결과)", "+0.23/SD (Holm < 0.001)", "연관"],
            ["시동 충전 깊이 조정 폭", "아니오 (시동 중)", "+0.22/SD (Holm < 0.001)", "연관"],
            ["주말에 걸침", "아니오 (결과)", "+0.80%p, n = 31", "연관"],
            ["유당 0.045 mm 체 잔류", "예 (수입 기준)", "+0.13/SD (Holm 0.11)", "가설"],
            ["실린더 높이", "예 (설정값)", "−0.41/SD (Holm 0.12)", "가설"],
            ["전분 pH", "예 (수입 기준)", "+0.13/SD (Holm 0.23)", "약한 가설"],
            ["나머지 원료·설정값 22개", "예", "p ≥ 0.05", "근거 없음"],
        ],
    },
    "pfmea": {
        "src": "docs/phases/improve.md 5절",
        "head": ["개선안", "고장 형태", "S", "O", "D", "RPN", "우선순위"],
        "rows": [
            ["캠페인 병합", "세척 밸리데이션 최대 캠페인 길이 초과", 9, 3, 3, 81, "높음"],
            ["캠페인 병합", "세척 전 대기(dirty hold time) 초과", 8, 2, 4, 64, "높음"],
            ["캠페인 병합", "다른 제품의 생산 지연(결품)", 8, 3, 4, 96, "높음"],
            ["실린더 높이 기준", "허가된 설정 범위 이탈", 8, 2, 3, 48, "높음"],
            ["캠페인 병합", "앞당김 생산으로 재고·유효기간 소모", 5, 6, 3, 90, "보통"],
            ["캠페인 병합", "캠페인 안 API 로트 교체 증가", 4, 5, 4, 80, "보통"],
            ["유당 로트 우선 배정", "공급 부족 시 기준 밖 로트 사용", 3, 5, 5, 75, "낮음"],
            ["캠페인 병합", "긴 캠페인 후반 펀치 마모·스티킹", 5, 3, 4, 60, "낮음"],
        ],
        "note": "심각도 8 이상은 RPN과 관계없이 먼저 대응한다(ICH Q9, AIAG-VDA AP). 점수는 가상 팀이 매겼다",
    },
    "control_plan": {
        "src": "docs/phases/control.md 5절",
        "head": ["#", "항목", "주기", "기준", "담당"],
        "rows": [
            [1, "주 규칙 준수율 (3개월 이동)", "월", "경고 < 80%, 조치 < 70%", "생산 계획"],
            [2, "관리도 A·B·C", "배치마다 (C는 캠페인 끝)", "한계 밖", "공정 엔지니어"],
            [3, "시동 폐기 관리도 D", "배치마다", "한계 밖", "공정 엔지니어"],
            [4, "수율 대조 (8D 대책)", "배치 판정 전", "|기록 − 계수기| ≤ 2%p", "QA"],
            [5, "개선 효과 재추정", "분기", "95% 구간 상한 < 0", "6시그마 담당"],
            [6, "관리 한계 재설정", "연 1회 또는 공정 변경 시", "변경관리 승인 후", "공정 엔지니어, QA"],
            [7, "규칙 문턱·관리 한계 변경", "변경 시", "ICH Q10 영향 평가", "QA"],
        ],
    },
    "charts": {
        "src": "docs/phases/control.md 2절",
        "rows": [
            ["A", "배치 I", "로그 손실 잔차 / 함량별 SD", "±3"],
            ["B", "EWMA", "A와 같은 값, λ = 0.2", "±L·√(λ/(2−λ)), L은 함량별"],
            ["C", "캠페인", "캠페인 평균 잔차", "±3√(τ² + σ²w/n)"],
            ["D", "시동 폐기", "로그 시동 폐기 잔차 / 함량별 SD", "±3"],
        ],
    },
    "eightd": {
        "src": "docs/8d/8d-batch-82.md",
        "rows": [
            ["현상", "배치 82 기록 타정 수율 90.43%, 계수기 기준 98.58%보다 8.15%p 낮음 (강건 z −19.7)"],
            ["발생 원인", "미확정. 기록 오류와 실제 하류 손실을 데이터로 가를 수 없다"],
            ["유출 원인", "유력(절차서 확인 전). 기록 수율과 계수기 수율을 대조하는 절차가 없었다"],
            ["대책", "수율 대조 규칙: 차이가 2%p를 넘으면 판정 전 조사 (21 CFR 211.192). 관리 계획 4번"],
        ],
    },
    "actions": {
        "src": "docs/final-report.md 9절",
        "rows": [
            [
                "시동 폐기를 직접 줄이는 DOE",
                "2^(4−1) 16회로 시작해 순차 확장. 첫 배치 정제 수지 실측으로 반응 변수부터 정한다",
                "계획",
            ],
            ["미계측 손실의 정체 밝히기", "손실의 43%. 샘플 수, 호퍼 잔량, 분진 칭량 기록부터", "계획"],
            ["5mg 조사", "홀드아웃에서 같은 배치 크기끼리도 2.32 → 3.18%로 상승. 캠페인 3개라 원인 미상", "계획"],
            [
                "주 규칙은 따로 재검증하지 않음",
                "검정력상 짧은 캠페인 17~24개 필요, 자연 발생 속도로 최대 13년. 규칙은 비용이 거의 없어 유지",
                "결정",
            ],
            ["다음 사전 등록 보완", "판정 가드를 대상 계수 식별성으로, 대조군 소멸 대비 대체 판정을 미리 둔다", "계획"],
        ],
    },
}


def main() -> None:
    SITE.mkdir(exist_ok=True)
    (SITE / "img").mkdir(exist_ok=True)
    data = build()
    data["measured"] = measured_extras()
    data["docs"] = CURATED
    (SITE / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in IMAGES:
        shutil.copy2(REP / "figures" / name, SITE / "img" / name)
    shutil.copy2(ROOT / "docs" / "final-report.md", SITE / "final-report.md")
    print("wrote site/data.json, final-report.md and", len(IMAGES), "image(s)")


if __name__ == "__main__":
    main()
