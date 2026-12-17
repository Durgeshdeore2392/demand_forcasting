import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
from metrics import wape, bias, conformal_quantile, safety_stock


def test_wape_perfect_and_zero_demand():
    assert wape([1, 2, 3], [1, 2, 3]) == 0
    assert np.isfinite(wape([0, 0], [1, 1]))


def test_bias_sign():
    assert bias([10, 10], [12, 12]) > 0
    assert bias([10, 10], [8, 8]) < 0


def test_conformal_covers():
    rng = np.random.default_rng(0)
    cal, new = np.abs(rng.normal(size=2000)), np.abs(rng.normal(size=2000))
    assert abs((new <= conformal_quantile(cal, 0.9)).mean() - 0.9) < 0.03


def test_safety_stock_scales_with_sqrt_lead_time():
    assert abs(safety_stock(5, 16, 1.645) / safety_stock(5, 4, 1.645) - 2) < 1e-9
