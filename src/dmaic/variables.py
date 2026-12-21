"""Variable dictionary and the pre-registered X allow-lists (Measure, step 1).

Each variable carries
* ``stage``        when it is known in the life of a batch
* ``controllable`` whether it can be fixed before the batch runs (a setpoint,
                   a planning decision or an incoming-material acceptance limit)
* ``role``         x / y / y_component / id / excluded

Stages, in time order:
plan      planning decisions known before production (product, batch size, schedule)
raw       incoming raw-material test results (known before production)
setting   press settings or summaries that track a setpoint closely
startup   values measured during the press start-up phase
run       values measured while the press runs (results of the process, not settings)
ipc       in-process control tests on uncoated tablets
coated    tests on coated tablets (after the scope of this project)
final     release tests
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

STAGE_ORDER = ["plan", "raw", "setting", "startup", "run", "ipc", "coated", "final"]


@dataclass(frozen=True)
class Var:
    name: str
    source: str  # lab / process / derived
    stage: str
    controllable: bool
    role: str  # x, y, y_component, id, excluded
    unit: str
    note: str = ""


def _v(name: str, source: str, stage: str, ctrl: bool, role: str, unit: str, note: str = "") -> Var:
    return Var(name, source, stage, ctrl, role, unit, note)


VARIABLES: list[Var] = [
    # identifiers and planning
    _v("batch", "lab", "plan", False, "id", "-"),
    _v("code", "lab", "plan", False, "id", "-", "product code; 25 levels, sparse in the holdout"),
    _v("api_code", "lab", "plan", False, "id", "-", "API source/grade code"),
    _v("api_batch", "lab", "raw", False, "id", "-", "API lot; grouping only"),
    _v("smcc_batch", "lab", "raw", False, "id", "-", "SMCC lot; grouping only"),
    _v("lactose_batch", "lab", "raw", False, "id", "-", "lactose lot; grouping only"),
    _v("starch_batch", "lab", "raw", False, "id", "-", "starch lot; grouping only"),
    _v("campaign_id", "derived", "plan", False, "id", "-", "(code, campaign) from the time series"),
    _v("strength_mg", "derived", "plan", False, "x", "mg", "registered product strength"),
    _v("size", "lab", "plan", False, "x", "tablets",
       "registered batch size; changing it needs change control, out of scope as a rule"),
    _v("start_ym", "derived", "plan", False, "id", "yyyymm",
       "time; not an X (the holdout lies outside its range, a model would extrapolate)"),
    _v("campaign_pos", "derived", "plan", False, "x", "-",
       "position in the campaign; the first batch cannot be avoided, so not a rule"),
    _v("campaign_len", "derived", "plan", True, "x", "batches",
       "realised campaign length as a proxy for the planned length (no plan record); reverse causation "
       "possible if poor batches end a campaign early; rule candidate only, not an H1 predictor"),
    # raw materials (controllable through incoming acceptance limits)
    _v("api_water", "lab", "raw", True, "x", "%"),
    _v("api_total_impurities", "lab", "raw", True, "x", "%"),
    _v("api_l_impurity", "lab", "raw", True, "x", "%"),
    _v("api_content", "lab", "raw", True, "x", "%"),
    _v("api_ps01", "lab", "raw", True, "x", "um", "particle size d10"),
    _v("api_ps05", "lab", "raw", True, "x", "um", "particle size d50"),
    _v("api_ps09", "lab", "raw", True, "x", "um", "particle size d90"),
    _v("lactose_water", "lab", "raw", True, "x", "%"),
    _v("lactose_sieve0045", "lab", "raw", True, "x", "%", "residue on 0.045 mm"),
    _v("lactose_sieve015", "lab", "raw", True, "x", "%", "residue on 0.15 mm"),
    _v("lactose_sieve025", "lab", "raw", True, "x", "%", "residue on 0.25 mm"),
    _v("smcc_water", "lab", "raw", True, "x", "%"),
    _v("smcc_td", "lab", "raw", True, "x", "g/ml", "tapped density"),
    _v("smcc_bd", "lab", "raw", True, "x", "g/ml", "bulk density"),
    _v("smcc_ps01", "lab", "raw", True, "x", "um"),
    _v("smcc_ps05", "lab", "raw", True, "x", "um"),
    _v("smcc_ps09", "lab", "raw", True, "x", "um"),
    _v("starch_ph", "lab", "raw", True, "x", "-"),
    _v("starch_water", "lab", "raw", True, "x", "%"),
    # press settings and setpoint-tracking summaries
    _v("tbl_speed_mean", "process", "setting", True, "x", "tablets/h", "mean speed excl. stops; tracks the setpoint"),
    _v("fom_mean", "process", "setting", True, "x", "rpm", "filling device speed; tracks the setpoint"),
    _v("main_CompForce mean", "process", "setting", True, "x", "kN", "tracks the force target"),
    _v("main_CompForce_median", "process", "setting", True, "x", "kN", "tracks the force target"),
    _v("pre_CompForce_mean", "process", "setting", True, "x", "kN", "tracks the pre-compression target"),
    _v("cyl_height_mean", "process", "setting", True, "x", "mm", "cylindrical (punch gap) height setting"),
    # start-up phase
    _v("SREL_startup_mean", "process", "startup", False, "x", "%", "force variability during start-up"),
    _v("Startup_tbl_fill_maxDifference", "process", "startup", False, "x", "mm"),
    _v("Startup_main_CompForce_mean", "process", "startup", False, "x", "kN"),
    _v("Startup_tbl_fill_mean", "process", "startup", False, "x", "mm"),
    # running process (results of the process)
    _v("weekend", "process", "run", False, "x", "yes/no",
       "batch ran over a weekend; long or stopped batches reach the weekend, so a result, not a plan"),
    _v("tbl_speed_change", "process", "run", False, "x", "count"),
    _v("tbl_speed_0_duration", "process", "run", False, "x", "time units", "time at speed 0"),
    _v("fom_change", "process", "run", False, "x", "count"),
    _v("SREL_production_mean", "process", "run", False, "x", "%"),
    _v("SREL_production_max", "process", "run", False, "x", "%"),
    _v("main_CompForce_sd", "process", "run", False, "x", "kN"),
    _v("tbl_fill_mean", "process", "run", False, "x", "mm", "fill depth is moved by the weight/force control loop"),
    _v("tbl_fill_sd", "process", "run", False, "x", "mm"),
    _v("stiffness_mean", "process", "run", False, "x", "N"),
    _v("stiffness_max", "process", "run", False, "x", "N"),
    _v("stiffness_min", "process", "run", False, "x", "N"),
    _v("ejection_mean", "process", "run", False, "x", "N"),
    _v("ejection_max", "process", "run", False, "x", "N"),
    _v("ejection_min", "process", "run", False, "x", "N"),
    # in-process control on uncoated tablets
    _v("tbl_min_thickness", "lab", "ipc", False, "x", "mm"),
    _v("tbl_max_thickness", "lab", "ipc", False, "x", "mm"),
    _v("tbl_min_weight", "lab", "ipc", False, "x", "mg"),
    _v("tbl_max_weight", "lab", "ipc", False, "x", "mg"),
    _v("tbl_rsd_weight", "lab", "ipc", False, "x", "%"),
    _v("tbl_min_hardness", "lab", "ipc", False, "x", "N"),
    _v("tbl_max_hardness", "lab", "ipc", False, "x", "N"),
    _v("tbl_av_hardness", "lab", "ipc", False, "excluded", "N",
       "average outside min-max (all data 47.7%, analysis 77%)"),
    _v("tbl_max_diameter", "lab", "ipc", False, "x", "mm", "tooling size; fixed per product"),
    _v("tbl_tensile", "lab", "ipc", False, "x", "MPa"),
    # coated tablets
    _v("fct_min_thickness", "lab", "coated", False, "excluded", "mm", "after the scope"),
    _v("fct_max_thickness", "lab", "coated", False, "excluded", "mm", "after the scope"),
    _v("fct_rsd_weight", "lab", "coated", False, "excluded", "%", "after the scope"),
    _v("fct_min_hardness", "lab", "coated", False, "excluded", "N", "after the scope"),
    _v("fct_max_hardness", "lab", "coated", False, "excluded", "N", "after the scope"),
    _v("fct_av_hardness", "lab", "coated", False, "excluded", "N", "average outside min-max in 34% of batches"),
    _v("fct_max_diameter", "lab", "coated", False, "excluded", "mm", "after the scope"),
    _v("fct_tensile", "lab", "coated", False, "excluded", "MPa", "after the scope"),
    # yield and its components
    _v("batch_yield", "lab", "coated", False, "y", "%", "primary Y = 100 - batch_yield"),
    _v("tbl_yield", "lab", "ipc", False, "y_component", "%"),
    _v("startup_waste", "process", "startup", False, "y_component", "tablets"),
    _v("total_waste", "process", "run", False, "y_component", "tablets/100k", "normalised press rejects"),
    # final release tests
    _v("dissolution_av", "lab", "final", False, "y", "%", "secondary Y1"),
    _v("dissolution_min", "lab", "final", False, "y", "%", "secondary Y1"),
    _v("impurities_total", "lab", "final", False, "y", "%", "secondary Y2"),
    _v("impurity_o", "lab", "final", False, "excluded", "%", "component of impurities_total"),
    _v("impurity_l", "lab", "final", False, "excluded", "%", "component of impurities_total"),
    _v("resodual_solvent", "lab", "final", False, "excluded", "%", "not a project Y"),
    # Process.csv duplicates of final tests (design section 2)
    _v("Drug release average (%)", "process", "final", False, "excluded", "%", "duplicate of lab result"),
    _v("Drug release min (%)", "process", "final", False, "excluded", "%", "duplicate of lab result"),
    _v("Residual solvent", "process", "final", False, "excluded", "%", "duplicate of lab result"),
    _v("Total impurities", "process", "final", False, "excluded", "%", "duplicate of lab result"),
    _v("Impurity O", "process", "final", False, "excluded", "%", "duplicate of lab result"),
    _v("Impurity L", "process", "final", False, "excluded", "%", "duplicate of lab result"),
]

BY_NAME = {v.name: v for v in VARIABLES}


def table() -> pd.DataFrame:
    return pd.DataFrame([v.__dict__ for v in VARIABLES])


def _stage_le(stage: str, last: str) -> bool:
    return STAGE_ORDER.index(stage) <= STAGE_ORDER.index(last)


# Known only after the campaign ends, so not usable to predict a batch.
NOT_PREDICTORS = {"campaign_len"}


def predictors(up_to_stage: str = "ipc") -> list[str]:
    """X allow-list for prediction (H1): role x, known by ``up_to_stage``."""
    return [
        v.name for v in VARIABLES if v.role == "x" and _stage_le(v.stage, up_to_stage) and v.name not in NOT_PREDICTORS
    ]


def rule_candidates() -> list[str]:
    """X allow-list for improvement rules (H2): controllable before the batch runs."""
    return [v.name for v in VARIABLES if v.role == "x" and v.controllable]
