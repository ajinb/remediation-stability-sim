"""Revision-1 harness additions: load profiles, arrival estimate, PI, KEDA-like policy."""
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
import analyze  # noqa: E402
from lab import PI, ArrivalEstimator, Obs, QueueRatio, RunConfig, rate_at, run  # noqa: E402
from twin import FakeSlot, VirtualClock  # noqa: E402

BASE = RunConfig(run_id="t", policy="proportional", gain=0.3, mu=0.97, r_max=45)


def twin(cfg, **plant):
    slot = FakeSlot(mu=0.97, mu_jitter=0.0, seed=0, **plant)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.jsonl"
        run(slot, cfg, p, clock=VirtualClock(slot))
        return analyze.metrics(p), [l for l in p.read_text().splitlines() if '"step"' in l]


def test_rate_profiles():
    ramp = replace(BASE, load_profile="ramp", load_amp=0.5, load_start=10, load_len=20)
    assert rate_at(ramp, 9) == 6.0 and rate_at(ramp, 20) == 7.5 and rate_at(ramp, 60) == 9.0
    sine = replace(BASE, load_profile="sine", load_amp=0.3, load_start=10, load_len=24)
    assert rate_at(sine, 10) == 6.0 and math.isclose(rate_at(sine, 16), 7.8)


def test_estimator_modes():
    cfg = replace(BASE, lambda_est="bias", lambda_bias=-0.2)
    assert math.isclose(ArrivalEstimator(cfg).update(0, []), 4.8)
    ew = ArrivalEstimator(replace(BASE, lambda_est="ewma", ewma_alpha=1.0))
    obs = [Obs(step=0, t=0.0, queue=100, done=0, replicas=6, running=6),
           Obs(step=1, t=5.0, queue=110, done=30, replicas=6, running=6)]
    assert math.isclose(ew.update(2, obs), 8.0)        # (10 + 30) / 5


def test_pi_removes_feedforward_offset():
    biased = replace(BASE, lambda_est="bias", lambda_bias=-0.2, steps=120)
    p, _ = twin(replace(biased, policy="proportional", gain=0.2))
    pi, _ = twin(replace(biased, policy="pi", gain=0.2, ki=0.01))
    assert abs(pi["mean_error_tail"]) < 0.5 * abs(p["mean_error_tail"])


def test_queue_ratio_settles_at_a_lambda_over_mu():
    a = 5
    cfg = replace(BASE, policy="queue_ratio", gain=float(a), sensor_delay=0, setpoint=round(a * 6 / 0.97), steps=90)
    m, _ = twin(cfg)
    assert m["settled"]


def test_ramp_load_is_followed_and_logged():
    cfg = replace(BASE, load_profile="ramp", load_amp=0.5, load_start=5, load_len=10, steps=40)
    _, lines = twin(cfg)
    assert '"lambda_true": 9.0' in lines[-1]


def test_slow_start_plant_is_slower():
    fast, _ = twin(replace(BASE, steps=60))
    slow, _ = twin(replace(BASE, steps=60), start_extra_min=5.0, start_extra_max=10.0)
    assert slow["peak_error"] >= fast["peak_error"]
