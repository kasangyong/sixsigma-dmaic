"""Sigma level and DPMO of the tableting yield loss, analysis period only.

    python scripts/run_sigma_level.py

One tablet is one opportunity; a lost tablet (startup waste, run waste, unmeasured, post-tableting) is one defect.
DPMO = lost tablets / tablets planned x 1e6. The long-term Z is the normal quantile of the yield; the short-term
sigma level adds the conventional 1.5 shift (Motorola convention). Both are reported because the shift is a
convention, not something this data measured.

Writes reports/measure/sigma_level.json and reports/measure/sigma_level.csv.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from scipy.stats import norm

from dmaic import config

OUT = config.REPORTS / "measure"
SHIFT = 1.5


def level(lost: float, total: float) -> dict[str, float]:
    p = lost / total
    z_lt = float(norm.ppf(1 - p))
    return {"loss_pct": p * 100, "dpmo": p * 1e6, "z_long_term": z_lt, "sigma_level_short_term": z_lt + SHIFT}


def main() -> None:
    f = pd.read_parquet(config.INTERIM / "measure_frame_analysis.parquet")
    f = f.assign(lost=f["size"] * f["loss"] / 100.0)
    rows: list[dict[str, Any]] = []
    for _, g in f.groupby("strength_mg"):
        rows.append({"strength_mg": int(g["strength_mg"].iloc[0]), "batches": len(g), "tablets": float(g["size"].sum()),
                     "lost_tablets": float(g["lost"].sum()), **level(g["lost"].sum(), g["size"].sum())})
    rows.append({"strength_mg": "all", "batches": len(f), "tablets": float(f["size"].sum()),
                 "lost_tablets": float(f["lost"].sum()), **level(f["lost"].sum(), f["size"].sum())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sigma_level.csv", index=False)

    measure = json.loads((OUT / "measure_results.json").read_text(encoding="utf-8"))
    goal_pct = measure["target_standardised"]["goal_standardised_pct"]
    goal = level(goal_pct, 100.0)
    result: dict[str, Any] = {
        "definition": "opportunity = one tablet planned; defect = one tablet lost; 1.5 shift added for short-term",
        "by_strength": table.to_dict(orient="records"),
        "goal_standardised": goal,
        "six_sigma_reference": {"dpmo": 3.4, "loss_pct": 3.4e-4},
    }
    (OUT / "sigma_level.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table[["strength_mg", "loss_pct", "dpmo", "z_long_term", "sigma_level_short_term"]].round(3).to_string())
    print("goal", {k: round(v, 3) for k, v in goal.items()})


if __name__ == "__main__":
    main()
