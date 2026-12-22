"""Revision-1 studies (TCC-2026-09-0808): simulation answers to the reviewers.

    python analysis/r1_studies.py --out data/r1sim

S1  continuous-time limits: g*(L)(L+1) -> pi/2 (Hayes) and (L+1) g_fast(L) -> 1/e
    (Lambert-W optimum), i.e. the discrete results are analogues (R1.1a).
S2  non-integer delay D/T: boundary as a function of the fractional part (R1.1b).
S3  cooldowns: per-cycle factor |1 - h g kappa| at g = 1 versus g = 1/h, and twin
    runs of both against the pulse (R1.2).
S4  feedforward error and time-varying load on the twin: exact, biased and
    EWMA-estimated arrival rate; step, ramp and sine loads; proportional,
    pulse, predictor and PI controllers (R1.3, R3.5).
S5  PI baseline: gain grid on the twin, tuned on the step load (R3.7).
S6  steady offset of the pulse under a feedforward error, against its prediction (R1.3).

All twin runs use the same harness, policies and trace format as the cluster
(cluster/lab.py on cluster/twin.py), with the v1 calibration (mu 0.97 jobs/s,
start lag 1.8 s, stop lag 1.0 s) and a small per-pod throughput jitter.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "cluster"))

import theory  # noqa: E402
import analyze  # noqa: E402
from lab import RunConfig, run  # noqa: E402
from twin import FakeSlot, VirtualClock  # noqa: E402

BASE = RunConfig(run_id="", policy="proportional", T=5.0, steps=70, warmup_steps=4,
                 arrival_rate=6.0, mu=0.97, setpoint=150, burst=100, burst_step=3,
                 sensor_delay=1, dead_time=2, r_min=1, r_max=45)
L3 = 3
PHI = 0.3


def twin_run(cfg: RunConfig, seed: int = 0, mu_jitter: float = 0.03, **plant) -> dict:
    slot = FakeSlot(mu=0.97, mu_jitter=mu_jitter, seed=seed, **plant)
    clock = VirtualClock(slot)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.jsonl"
        run(slot, replace(cfg, seed=seed), path, clock=clock)
        m = analyze.metrics(path)
    return m


# ---------------------------------------------------------------------------- S1, S2
def s1_limits() -> list[dict]:
    rows = []
    for L in (1, 2, 3, 5, 10, 20, 50, 200):
        rows.append({"L": L,
                     "g_star_times_L1": theory.g_star(L) * (L + 1),
                     "g_fast_times_L1": theory.g_fastest(L) * (L + 1),
                     "pi_over_2": math.pi / 2, "inv_e": 1 / math.e})
    return rows


def s2_fractional() -> list[dict]:
    """D/T = L + f: the fractional part f splits each command's effect between lags
    L and L+1, the same split the plant model uses for actuation (phi)."""
    rows = []
    for L in (1, 2, 3, 5):
        for f in (0.0, 0.25, 0.5, 0.75):
            g = theory.g_star_numeric(L, f) if f > 0 else theory.g_star(L)
            rows.append({"L": L, "f": f, "D_over_T": L + f, "g_boundary": g,
                         "g_star_L": theory.g_star(L), "g_star_L1": theory.g_star(L + 1)})
    return rows


# -------------------------------------------------------------------------------- S3
def s3_cooldown(seeds=range(5)) -> dict:
    factors = []
    for h in (2, 3, 4, 6):
        for kappa in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            factors.append({"hold": h, "kappa": kappa,
                            "factor_g1": theory.cooldown_cycle_factor(1.0, kappa, h),
                            "factor_g_1_over_h": theory.cooldown_cycle_factor(1.0 / h, kappa, h),
                            "factor_pulse_g1": theory.gated_cycle_factor(1.0, kappa)})
    runs = []
    cells = [("cooldown-g1-h4", dict(policy="cooldown", gain=1.0, hold=4)),
             ("cooldown-g0.25-h4", dict(policy="cooldown", gain=0.25, hold=4)),
             # a command stays in force for the hold plus the dead time (2 periods here),
             # so the gain sized for the time in force is 1/(4+2)
             ("cooldown-g0.167-h4", dict(policy="cooldown", gain=round(1 / 6, 4), hold=4)),
             ("pulse-g1", dict(policy="pulse", gain=1.0))]
    for name, kw in cells:
        for s in seeds:
            m = twin_run(replace(BASE, run_id=name, **kw), seed=s)
            runs.append({"cell": name, "seed": s, **pick(m)})
    return {"factors": factors, "twin": runs}


# -------------------------------------------------------------------------------- S4
LOADS = {"step": dict(load_profile="step"),
         "ramp": dict(load_profile="ramp", load_amp=0.5, load_start=10, load_len=24),
         "sine": dict(load_profile="sine", load_amp=0.3, load_start=10, load_len=24)}
ESTS = {"exact": dict(lambda_est="exact"),
        "bias-0.2": dict(lambda_est="bias", lambda_bias=-0.2),
        "bias-0.1": dict(lambda_est="bias", lambda_bias=-0.1),
        "bias+0.1": dict(lambda_est="bias", lambda_bias=0.1),
        "bias+0.2": dict(lambda_est="bias", lambda_bias=0.2),
        "ewma": dict(lambda_est="ewma", ewma_alpha=0.3)}


def controllers(pi_gains: tuple[float, float]) -> dict:
    g_star = theory.g_star_numeric(L3, PHI)
    return {"proportional-0.5x": dict(policy="proportional", gain=round(0.5 * g_star, 4)),
            "pulse-g1": dict(policy="pulse", gain=1.0),
            "predictor-g1": dict(policy="predictor", gain=1.0),
            "pi-tuned": dict(policy="pi", gain=pi_gains[0], ki=pi_gains[1])}


def s4_feedforward(pi_gains, seeds=range(4)) -> list[dict]:
    rows = []
    for cname, ckw in controllers(pi_gains).items():
        for lname, lkw in LOADS.items():
            for ename, ekw in ESTS.items():
                for s in seeds:
                    cfg = replace(BASE, run_id=f"{cname}-{lname}-{ename}", **ckw, **lkw, **ekw)
                    m = twin_run(cfg, seed=s)
                    rows.append({"controller": cname, "load": lname, "estimate": ename, "seed": s, **pick(m)})
    return rows


def s4_theory_offset() -> list[dict]:
    """Steady backlog offset from a feedforward error eps (lambda_hat = (1+eps) lambda).
    Proportional: e_ss = -eps lambda T / g. Pulse with cycle length C seconds:
    e* = -eps lambda C / (g kappa), so the offset grows with the decision cycle,
    which includes the loop delay."""
    lam, T = 6.0, 5.0
    g_p = 0.5 * theory.g_star_numeric(L3, PHI)
    rows = []
    for eps in (-0.2, -0.1, 0.1, 0.2):
        for C in (15.0, 25.0, 40.0):
            rows.append({"eps": eps, "proportional_g": g_p, "e_ss_proportional": -eps * lam * T / g_p,
                         "pulse_cycle_s": C, "e_star_pulse_g1": -eps * lam * C})
    return rows


# -------------------------------------------------------------------------------- S5
def s5_pi_grid(seeds=range(3)) -> tuple[list[dict], tuple[float, float]]:
    rows = []
    for kp in (0.05, 0.1, 0.15, 0.2, 0.3):
        for ki in (0.0, 0.01, 0.02, 0.04, 0.08):
            agg = []
            for est in ("exact", "bias-0.1"):
                for s in seeds:
                    cfg = replace(BASE, run_id=f"pi-{kp}-{ki}", policy="pi", gain=kp, ki=ki, **ESTS[est])
                    agg.append(twin_run(cfg, seed=s))
            score = sum(m["backlog_job_seconds_excess"] + abs(m["mean_error_tail"] or 0) * 100 for m in agg) / len(agg)
            settled = sum(1 for m in agg if m["settled"]) / len(agg)
            rows.append({"kp": kp, "ki": ki, "score": score, "settled_share": settled,
                         "mean_settle": mean([m["settle_steps"] for m in agg if m["settle_steps"] is not None]),
                         "mean_abs_tail": mean([m["mean_abs_error_tail"] for m in agg])})
    ok = [r for r in rows if r["settled_share"] == 1.0] or rows
    best = min(ok, key=lambda r: r["score"])
    return rows, (best["kp"], best["ki"])


# -------------------------------------------------------------------------------- S6
def s6_pulse_offset(seeds=range(4)) -> list[dict]:
    """Steady offset of the event-gated pulse under a feedforward error. The steady
    count is an integer, so the error that matters is delta = mu r0 - lambda with r0
    the rounded count. Prediction at decision instants: e* = -delta C T / (g kappa),
    C the decision cycle in periods, which contains the latency."""
    out = []
    for dead in (0, 2, 4):
        for eps in (-0.2, 0.2):
            errs, cyc = [], []
            for s in seeds:
                cfg = replace(BASE, run_id="s6", policy="pulse", gain=1.0, dead_time=dead, steps=140, **ESTS[f"bias{eps:+}"])
                slot = FakeSlot(mu=0.97, mu_jitter=0.03, seed=s)
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d) / "t.jsonl"
                    run(slot, cfg, p, clock=VirtualClock(slot))
                    _, steps = analyze.load(p)
                q = {x["k"]: x["queue"] for x in steps}
                ks = [x["k"] for x in steps if x.get("decision") is not None and x["k"] >= 60]
                errs += [q[k - cfg.sensor_delay] - cfg.setpoint for k in ks]
                cyc += [b - a for a, b in zip(ks, ks[1:])]
            r0 = round(BASE.arrival_rate * (1 + eps) / BASE.mu)
            C = sum(cyc) / len(cyc)
            out.append({"dead_time": dead, "eps": eps, "r0": r0, "cycle": C, "measured": sum(errs) / len(errs),
                        "predicted": -(BASE.mu * r0 - BASE.arrival_rate) * C * BASE.T, "n": len(errs)})
    return out


def s2b_horizon_rule(Lmax: int = 40) -> dict:
    """min over L and the fractional part f of g*(L, f) (L + f + 1): above pi/2 means
    H > (2/pi)(D + T) stays sufficient when D/T is not an integer (numerical check)."""
    pts = [(theory.g_star_numeric(L, f / 20) * (L + f / 20 + 1), L, f / 20) for L in range(1, Lmax + 1) for f in range(20)]
    v, L, f = min(pts)
    mono = all(theory.g_star_numeric(L, f / 20) > theory.g_star_numeric(L, (f + 1) / 20 - 1e-9)
               for L in range(1, Lmax + 1) for f in range(20))
    return {"min_product": v, "at": [L, f], "pi_over_2": math.pi / 2, "monotone_in_f": mono, "Lmax": Lmax}


# ------------------------------------------------------------------------------ utils
KEEP = ("settled", "settle_steps", "peak_error", "undershoot", "queue_empty_steps", "envelope_rate",
        "pod_seconds_excess", "backlog_job_seconds_excess", "mean_abs_error_tail", "mean_error_tail",
        "tail_amplitude", "decisions", "replica_changes")


def pick(m: dict) -> dict:
    return {k: m.get(k) for k in KEEP}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/r1sim")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None

    def want(x):
        return only is None or x in only

    if want("s1"):
        (out / "s1_limits.json").write_text(json.dumps(s1_limits(), indent=1))
    if want("s2"):
        (out / "s2_fractional.json").write_text(json.dumps(s2_fractional(), indent=1))
        (out / "s2b_horizon_rule.json").write_text(json.dumps(s2b_horizon_rule(), indent=1))
    if want("s6"):
        (out / "s6_pulse_offset.json").write_text(json.dumps(s6_pulse_offset(), indent=1))
    if want("s3"):
        (out / "s3_cooldown.json").write_text(json.dumps(s3_cooldown(), indent=1))
    pi_gains = None
    if want("s5"):
        rows, pi_gains = s5_pi_grid()
        (out / "s5_pi_grid.json").write_text(json.dumps({"grid": rows, "tuned": pi_gains}, indent=1))
    if want("s4"):
        if pi_gains is None:
            pi_gains = tuple(json.loads((out / "s5_pi_grid.json").read_text())["tuned"])
        (out / "s4_feedforward.json").write_text(json.dumps(s4_feedforward(pi_gains), indent=1))
        (out / "s4_theory_offset.json").write_text(json.dumps(s4_theory_offset(), indent=1))
    print("done", sorted(p.name for p in out.glob("*.json")))


if __name__ == "__main__":
    main()
