"""Write the variable dictionary and X allow-lists as a design appendix (frozen before modelling)."""

from __future__ import annotations

from dmaic import config, variables

STAGE_KO = {
    "plan": "계획", "raw": "원료", "setting": "설정값", "startup": "시동 중", "run": "생산 중",
    "ipc": "타정 IPC", "coated": "코팅 후", "final": "출하 시험",
}  # fmt: skip
ROLE_KO = {"x": "X", "y": "Y", "y_component": "Y 구성요소", "id": "식별자", "excluded": "제외"}


def main() -> None:
    t = variables.table()
    pred = set(variables.predictors("ipc"))
    rule = set(variables.rule_candidates())
    lines = [
        "# 부록 A: 변수 사전과 X 허용 목록",
        "",
        "Measure 첫 산출물(설계 5절 M-1). 모델링 전에 고정한다. 원본은 `src/dmaic/variables.py`이고,"
        " 이 파일은 `scripts/export_variables.py`가 만든다.",
        "",
        "- **H1 예측 허용**: 역할이 X이고 시점이 타정 IPC까지인 변수",
        "- **H2 규칙 허용**: 역할이 X이고 배치 전에 정할 수 있는 변수(계획, 원료 수입 기준, 설정값)",
        "- 설정값 대용 변수(평균 속도, 평균 압력)는 실제 설정값이 아니라 설정값을 따라가는 요약값이다."
        " 규칙으로 쓸 때는 '설정값을 이 범위로 둔다'로 옮긴다",
        "",
        f"H1 허용 {len(pred)}개, H2 허용 {len(rule)}개.",
        "",
        "| 변수 | 출처 | 시점 | 사전 조작 | 역할 | 단위 | H1 | H2 | 메모 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in t.itertuples():
        lines.append(
            f"| `{r.name}` | {r.source} | {STAGE_KO[r.stage]} | {'예' if r.controllable else '아니오'} | "
            f"{ROLE_KO[r.role]} | {r.unit} | {'O' if r.name in pred else ''} | {'O' if r.name in rule else ''} | "
            f"{r.note} |"
        )
    out = config.ROOT / "docs" / "design" / "appendix-a-variables.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out, len(t), len(pred), len(rule))


if __name__ == "__main__":
    main()
