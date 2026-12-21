"""Paths and fixed constants of the pre-registered design (docs/design/2026-12-21-dmaic-design.md)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
PHASES = ROOT / "docs" / "phases"

# Holdout = campaigns whose first batch starts in 2020-04 or later (design section 4).
HOLDOUT_FROM_YM = 202004

# The holdout can only be read once this file exists. It is created after the
# Improve and Control blanks of design section 6 are filled in (design section 4).
HOLDOUT_UNLOCK = PHASES / "holdout_unlock.md"

SEED = 20261221
N_BOOT = 10_000

STRENGTHS_MG = (5, 10, 20, 40)
