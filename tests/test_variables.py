from dmaic import io, variables


def test_every_raw_column_is_classified() -> None:
    lab = io.laboratory("analysis")
    proc = io.process_summary("analysis")
    raw_cols = (set(lab.columns) | set(proc.columns)) - {"strength", "start"}
    missing = raw_cols - set(variables.BY_NAME)
    assert not missing, missing


def test_allow_lists_exclude_outcomes() -> None:
    forbidden = {v.name for v in variables.VARIABLES if v.role in ("y", "y_component", "excluded", "id")}
    assert forbidden.isdisjoint(variables.predictors("ipc"))
    assert forbidden.isdisjoint(variables.rule_candidates())
    assert set(io.PROCESS_OUTCOME_COLUMNS).isdisjoint(variables.predictors("final"))


def test_rule_candidates_are_known_before_the_run() -> None:
    for name in variables.rule_candidates():
        assert variables.BY_NAME[name].stage in ("plan", "raw", "setting")


def test_reclassified_variables() -> None:
    assert "weekend" not in variables.rule_candidates()
    assert "campaign_pos" not in variables.rule_candidates()
    assert "campaign_len" in variables.rule_candidates()
    assert "start_ym" not in variables.predictors("ipc")
    assert "campaign_len" not in variables.predictors("ipc")
