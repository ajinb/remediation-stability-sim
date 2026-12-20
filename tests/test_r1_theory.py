"""Revision-1 additions to theory.py."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import theory  # noqa: E402


def test_weights_reduce_to_phi_model():
    # deterministic start lag 1.5 s at T = 5 s: phi = 0.3, sensor delay 1 + dead time 2 -> L = 3
    w = theory.weights_from_start_lag(3, 1.5, 1.5, 5.0)
    assert set(w) == {3, 4}
    assert abs(w[3] - 0.7) < 1e-9 and abs(w[4] - 0.3) < 1e-9
    assert abs(theory.g_star_weights(w) - theory.g_star_numeric(3, 0.3)) < 1e-6


def test_weights_sum_to_one():
    w = theory.weights_from_start_lag(1, 6.8, 11.8, 5.0)
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_continuous_limits():
    L = 400
    assert abs(theory.g_star(L) * (L + 1) - math.pi / 2) < 5e-3
    assert abs(theory.g_fastest(L) * (L + 1) - 1 / math.e) < 5e-3


def test_cooldown_sized_for_time_in_force_is_deadbeat():
    for h in (2, 4, 6):
        assert theory.cooldown_cycle_factor(1.0 / h, 1.0, h) < 1e-12
        assert theory.cooldown_cycle_factor(1.0, 1.0, h) >= 1.0
