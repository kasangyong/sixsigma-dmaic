import numpy as np
import pandas as pd
import pytest

from dmaic import clean, spc


def test_imr_limits_known_values() -> None:
    x = np.array([10.0, 12.0, 11.0, 13.0, 12.0])
    lim = spc.imr_limits(x)
    mr_bar = np.mean([2, 1, 2, 1])
    assert lim.mr_bar == pytest.approx(mr_bar)
    assert lim.sigma == pytest.approx(mr_bar / 1.128)
    assert lim.ucl == pytest.approx(x.mean() + 3 * mr_bar / 1.128)


def test_western_electric_rules() -> None:
    lim = spc.IMRLimits(center=0.0, sigma=1.0, lcl=-3.0, ucl=3.0, mr_bar=1.128, mr_ucl=3.7)
    x = np.array([0.5] * 9 + [4.0] + [-0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    we = spc.western_electric(x, lim)
    assert we["rule2"].iloc[8]  # nine on the high side
    assert we["rule1"].iloc[9]
    assert we["rule3"].iloc[-1]  # six increasing points (five rising steps)
    assert not we["rule1"].iloc[:9].any()


def test_ppl() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(90, 3, 5000)
    c = spc.ppl(x, 81)
    assert c.ppl_normal == pytest.approx(1.0, abs=0.05)
    assert c.frac_below_normal == pytest.approx(0.00135, abs=0.001)


def test_elapsed_seconds_restart_per_batch() -> None:
    ts = pd.DataFrame({"batch": [1, 1, 1, 2, 2]})
    assert clean.elapsed_seconds(ts).tolist() == [0, 10, 20, 0, 10]


def test_mean_gain_for_ppl() -> None:
    # mean 83.7, sd 3.3, LSL 80: Ppl 1.0 needs mean 89.9
    assert spc.mean_gain_for_ppl(83.7, 3.3, 80, 1.0) == pytest.approx(6.2)
    assert spc.mean_gain_for_ppl(95.0, 3.0, 80, 1.0) == 0.0
