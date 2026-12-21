import numpy as np
import pandas as pd

from dmaic import control


def _frame(rng: np.random.Generator, n_camp: int = 40, tau: float = 0.3, sd: float = 0.5) -> pd.DataFrame:
    rows = []
    for c in range(n_camp):
        s = 5 if c % 2 else 10
        u = rng.normal(0, tau)
        for k in range(int(rng.integers(1, 7))):
            loss = np.exp(0.3 + 0.5 * (k == 0) + u + rng.normal(0, sd))
            rows.append({"batch": len(rows) + 1, "strength_mg": s, "campaign_id": f"c{c}", "first": int(k == 0),
                         "loss": loss, "startup": loss / 2, "ts_incomplete": False})
    return pd.DataFrame(rows)


def test_residuals_are_centred_per_strength_and_first() -> None:
    f = _frame(np.random.default_rng(1))
    lim = control.fit_limits(f)
    r = control.residuals(f, "loss", lim.center)
    assert np.allclose(r.groupby([f["strength_mg"], f["first"]]).mean(), 0, atol=1e-12)


def test_variance_components_recover_between_campaign_spread() -> None:
    f = _frame(np.random.default_rng(2), n_camp=1500, tau=0.4, sd=0.3)
    lim = control.fit_limits(f)
    for s in (5, 10):
        assert abs(lim.tau2[s] - 0.16) < 0.03
        assert abs(lim.sigma_w2[s] - 0.09) < 0.01


def test_ewma_matches_recursion() -> None:
    z = np.array([1.0, -2.0, 0.5, 3.0])
    e, prev = [], 0.0
    for v in z:
        prev = control.LAMBDA * v + (1 - control.LAMBDA) * prev
        e.append(prev)
    assert np.allclose(control.ewma(z), e)


def test_campaign_chart_flags_only_last_batch() -> None:
    lim = control.ChartLimits(center={}, sigma={5: 1.0}, tau2={5: 0.0}, sigma_w2={5: 1.0})
    z = np.array([0.0, 0.0, 5.0, 5.0, 5.0, 0.0])
    run = np.array([0, 0, 1, 1, 1, 2])
    flags = control.chart_flags(z, run, 5, lim, ewma_L=100.0)
    assert flags["C"].tolist() == [False, False, False, False, True, False]
    assert flags["A"].tolist() == [False, False, True, True, True, False]


def test_calibrated_L_matches_textbook_for_iid_normal() -> None:
    # Lucas & Saccucci (1990): lambda 0.2, L about 2.86 gives an in-control ARL of about 370
    rng = np.random.default_rng(3)
    seqs = [rng.normal(size=5000) for _ in range(400)]
    L = control.calibrate_ewma_L(seqs, target_arl=370)
    assert 2.75 < L < 2.97


def test_correlated_data_needs_a_wider_ewma_limit() -> None:
    # campaign-like blocks sharing a random level: the EWMA drifts further, so L must grow to keep ARL0
    rng = np.random.default_rng(4)
    seqs = [np.repeat(rng.normal(0, 0.6, size=1000), 5)[:5000] + rng.normal(0, 0.8, size=5000) for _ in range(200)]
    seqs = [z / z.std() for z in seqs]
    assert control.calibrate_ewma_L(seqs, target_arl=370) > 3.0


def test_detection_delay_ignores_signals_before_start() -> None:
    flag = np.array([True, False, False, False, True, False])
    assert control.detection_delay(flag, 2) == 3.0
    assert control.detection_delay(flag, 5) == float("inf")


def test_startup_chart_skips_incomplete_time_series() -> None:
    lim = control.ChartLimits(center={}, sigma={5: 1.0}, tau2={5: 0.0}, sigma_w2={5: 1.0})
    z = np.zeros(3)
    zs = np.array([5.0, 5.0, 0.0])
    ok = np.array([True, False, True])
    flags = control.chart_flags(z, np.array([0, 0, 0]), 5, lim, 100.0, zs, ok)
    assert flags["D"].tolist() == [True, False, False]


def test_per_strength_L_is_used() -> None:
    lim = control.ChartLimits(center={}, sigma={5: 1.0, 10: 1.0}, tau2={5: 0.0, 10: 0.0},
                              sigma_w2={5: 1.0, 10: 1.0})
    z = np.full(30, 0.9)
    run = np.arange(30)
    assert control.chart_flags(z, run, 5, lim, {5: 2.0, 10: 10.0})["B"].any()
    assert not control.chart_flags(z, run, 10, lim, {5: 2.0, 10: 10.0})["B"].any()
