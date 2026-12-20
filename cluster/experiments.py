"""Experiment grids for the real-cluster study, sharded across plant slots.

    python experiments.py smoke  --slot 1
    python experiments.py e1     --slot 1 --shard 0/2 [--reps 2]
    python experiments.py e2     --slot 2 --shard 1/2

Each run writes <out>/<experiment>/<run_id>.jsonl; completed runs are skipped
on restart, so a shard can be re-launched after an interruption.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import RunConfig, Slot, run  # noqa: E402

DATA = Path(os.environ.get("STABILITY_DATA", Path.home() / ".local/share/stability-lab/data"))
SLOTS = {1: ("lab-1", 31001), 2: ("lab-2", 31002), 3: ("lab-3", 31003)}

# Plant constants from calibration (cluster/calibrate.py, 2026-09-14):
# mu ~ 0.97 jobs/s per worker; scale-up lands ~1.8 s after the patch (phi ~ 0.36
# of a 5 s period), scale-down ~1.0 s (phi ~ 0.2).
BASE = RunConfig(run_id="", policy="proportional", T=5.0, steps=70, warmup_steps=4,
                 arrival_rate=6.0, mu=0.97, setpoint=150, burst=100, burst_step=3,
                 sensor_delay=1, dead_time=0, r_min=1, r_max=45)


def gcrit(L: int, phi: float) -> float:
    """Stability boundary of e[k+1] = e[k] - g(1-phi) e[k-L] - g phi e[k-L-1]."""
    import numpy as np

    def rho(g: float) -> float:
        n = L + 2
        c = np.zeros(n + 1)
        c[0], c[1] = 1.0, -1.0
        c[n - 1] += g * (1 - phi)
        c[n] += g * phi
        return float(max(abs(np.roots(c))))

    lo, hi = 1e-6, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rho(mid) < 1 else (lo, mid)
    return lo


def grid_smoke() -> list[RunConfig]:
    return [replace(BASE, run_id="smoke-prop-g0.3-L1", gain=0.3, steps=20)]


def grid_e1(reps: int) -> list[RunConfig]:
    """Frontier validation: every-step proportional control across L and margin."""
    runs = []
    phi = 0.3
    for dead_time in (0, 1, 2, 4):
        L = BASE.sensor_delay + dead_time
        g_star = gcrit(L, phi)
        for margin in (0.6, 0.85, 1.15, 1.5):
            g = round(margin * g_star, 3)
            for rep in range(reps):
                runs.append(replace(BASE, run_id=f"e1-L{L}-m{margin}-r{rep}", gain=g,
                                    dead_time=dead_time, seed=rep,
                                    notes=json.dumps({"L": L, "margin": margin, "g_star_phi0.3": g_star})))
    return runs


def grid_e2(reps: int) -> list[RunConfig]:
    """Constructs at a naive operating point: full correction (g = 1) with L = 3."""
    dead_time = 2
    L = BASE.sensor_delay + dead_time
    g_star = gcrit(L, 0.3)
    g_opt = L ** L / (L + 1) ** (L + 1)
    configs = [
        ("baseline-g1", dict(policy="proportional", gain=1.0)),
        ("margin-half", dict(policy="proportional", gain=round(0.5 * g_star, 3))),
        ("fastest-gopt", dict(policy="proportional", gain=round(g_opt, 4))),
        ("predictor-g1", dict(policy="predictor", gain=1.0)),
        ("pulse-gated-g1", dict(policy="pulse", gain=1.0)),
        ("cooldown-g1-h4", dict(policy="cooldown", gain=1.0, hold=4)),
    ]
    runs = []
    for name, kw in configs:
        for rep in range(reps):
            runs.append(replace(BASE, run_id=f"e2-{name}-r{rep}", dead_time=dead_time, seed=rep,
                                notes=json.dumps({"L": L, "g_star_phi0.3": g_star, "g_opt": g_opt}), **kw))
    return runs


# ----------------------------------------------------------------- revision 1 grids
# Plant variants: "fast" is the v1 plant; "slow" adds 5-10 s of uniform start-up
# work per worker before it consumes (with readiness gated on it).
PLANTS = {"fast": dict(startup_min=0.0, startup_max=0.0), "slow": dict(startup_min=5.0, startup_max=10.0)}
LONG = 120           # steps for cells near a boundary, where decay is slow (10 min a run)
START_LAG = 1.8      # s, v1 calibration: patch to all new pods running
STOP_LAG = 1.0       # s, v1 calibration (scale-down lag 1.0-1.6 s)


def g_star_slow(sensor_delay: int, model: str = "updown") -> float:
    """Predicted limit on the slow plant. "start": start-lag weights only (the
    symmetric-lag analysis, conservative); "updown": equal mixture of start and
    stop lags (pre-registered prediction for E1c and E5)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import theory
    if model == "start":
        w = theory.weights_from_start_lag(sensor_delay, START_LAG + 5.0, START_LAG + 10.0, BASE.T)
    else:
        w = theory.weights_up_down(sensor_delay, START_LAG + 5.0, START_LAG + 10.0, STOP_LAG, BASE.T)
    return theory.g_star_weights(w)


def grid_e1b(reps: int) -> list[RunConfig]:
    """Boundary cells (R1.5a): 0.95 and 1.05 of the same predicted limit as E1."""
    runs = []
    for dead_time in (0, 1, 2, 4):
        L = BASE.sensor_delay + dead_time
        g_star = gcrit(L, 0.3)
        for margin in (0.95, 1.05):
            for rep in range(reps):
                runs.append(replace(BASE, run_id=f"e1b-L{L}-m{margin}-r{rep}", gain=round(margin * g_star, 3),
                                    dead_time=dead_time, seed=rep, steps=LONG,
                                    notes=json.dumps({"L": L, "margin": margin, "g_star_phi0.3": g_star,
                                                      "plant": "fast"})))
    return runs


def grid_e1c(reps: int) -> list[RunConfig]:
    """Slow start-up plant (R1.5b): limit predicted from the start-lag distribution."""
    g_star = g_star_slow(BASE.sensor_delay)
    g_start = g_star_slow(BASE.sensor_delay, "start")
    runs = []
    # 0.65 x the up/down prediction is the conservative start-lag-only limit
    for margin in (0.65, 0.9, 1.1, 1.4):
        for rep in range(reps):
            runs.append(replace(BASE, run_id=f"e1c-m{margin}-r{rep}", gain=round(margin * g_star, 4), seed=rep,
                                steps=LONG,
                                notes=json.dumps({"margin": margin, "g_star_updown": g_star,
                                                  "g_star_start_only": g_start, "plant": "slow"})))
    return runs


def grid_e2b(reps: int) -> list[RunConfig]:
    """Cooldown with gain sized for the time a command is in force (R1.2): hold 4
    plus dead time 2 = 6 periods, g = 1/6; the v1 g = 1 cooldown and the pulse are
    rerun on the new host as anchors."""
    dead_time = 2
    configs = [("cooldown-g0.167-h4", dict(policy="cooldown", gain=round(1 / 6, 4), hold=4)),
               ("cooldown-g1-h4", dict(policy="cooldown", gain=1.0, hold=4)),
               ("pulse-gated-g1", dict(policy="pulse", gain=1.0))]
    return [replace(BASE, run_id=f"e2b-{name}-r{rep}", dead_time=dead_time, seed=rep,
                    notes=json.dumps({"L": 3, "plant": "fast"}), **kw)
            for name, kw in configs for rep in range(reps)]


PI_TUNED = (0.2, 0.01)   # analysis/r1_studies.py S5, tuned on the twin


def grid_e6(reps: int) -> list[RunConfig]:
    """Time-varying load with an estimated arrival rate (R1.3)."""
    loads = {"ramp": dict(load_profile="ramp", load_amp=0.5, load_start=10, load_len=24),
             "sine": dict(load_profile="sine", load_amp=0.3, load_start=10, load_len=24)}
    g_half = round(0.5 * gcrit(3, 0.3), 3)
    ctrls = {"proportional-0.5x": dict(policy="proportional", gain=g_half),
             "pulse-g1": dict(policy="pulse", gain=1.0),
             "pi-tuned": dict(policy="pi", gain=PI_TUNED[0], ki=PI_TUNED[1])}
    return [replace(BASE, run_id=f"e6-{c}-{l}-ewma-r{rep}", dead_time=2, seed=rep, lambda_est="ewma",
                    notes=json.dumps({"L": 3, "plant": "fast", "load": l}), **ckw, **lkw)
            for c, ckw in ctrls.items() for l, lkw in loads.items() for rep in range(reps)]


KEDA_A = (5, 4, 3, 2)


def grid_e5(reps: int) -> list[RunConfig]:
    """KEDA redis-lists scaler on the slow plant (R1.4). Real KEDA/HPA decide on the
    cluster; the twin uses QueueRatio. setpoint = a * lambda / mu (the queue the
    HPA settles at), sensor delay 0 (the HPA reads the queue when it decides)."""
    g_star = g_star_slow(0)
    g_start = g_star_slow(0, "start")
    runs = []
    for a in KEDA_A + ("3-defaults",):
        a_num = 3 if a == "3-defaults" else a
        g = BASE.mu * BASE.T / a_num
        for rep in range(reps):
            runs.append(replace(BASE, run_id=f"e5-a{a}-r{rep}", policy="queue_ratio", gain=float(a_num),
                                sensor_delay=0, dead_time=0, seed=rep, r_max=60, steps=LONG,
                                setpoint=round(a_num * BASE.arrival_rate / BASE.mu),
                                notes=json.dumps({"a": a_num, "g": g, "g_star_updown": g_star,
                                                  "g_star_start_only": g_start, "margin": g / g_star,
                                                  "plant": "slow",
                                                  "hpa_behavior": "defaults" if a == "3-defaults" else "fast"})))
    return runs


def grid_smoke_r1() -> list[RunConfig]:
    """Short runs through the revision-1 paths: ramp load, EWMA estimate, PI."""
    return [replace(BASE, run_id="smoke-prop-g0.3-L1", gain=0.3, steps=20),
            replace(BASE, run_id="smoke-pi-ramp-ewma", policy="pi", gain=0.2, ki=0.01, steps=20,
                    lambda_est="ewma", load_profile="ramp", load_amp=0.5, load_start=5, load_len=10)]


def grid_e5smoke(reps: int) -> list[RunConfig]:
    return [replace(grid_e5(1)[2], run_id="e5smoke-a3", steps=20)]


GRIDS = {"smoke": lambda r: grid_smoke_r1(), "e5smoke": grid_e5smoke, "e1": grid_e1, "e2": grid_e2, "e1b": grid_e1b, "e1c": grid_e1c,
         "e2b": grid_e2b, "e6": grid_e6, "e5": grid_e5}


def plant_of(cfg: RunConfig) -> str:
    return json.loads(cfg.notes).get("plant", "fast") if cfg.notes else "fast"


def run_twin(experiment: str, grid: list[RunConfig]) -> None:
    """Pre-registration: the same grid on the virtual-time twin, written before the
    cluster runs to <DATA>/twin/<experiment>/."""
    from twin import FakeSlot, VirtualClock
    out_dir = DATA / "twin" / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in grid:
        extra = PLANTS[plant_of(cfg)]
        slot = FakeSlot(mu=0.97, mu_jitter=0.03, seed=cfg.seed, start_lag=START_LAG,
                        start_extra_min=extra["startup_min"], start_extra_max=extra["startup_max"])
        run(slot, cfg, out_dir / f"{cfg.run_id}.jsonl", clock=VirtualClock(slot))
    print(f"twin {experiment}: {len(grid)} runs -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=sorted(GRIDS))
    ap.add_argument("--slot", type=int, default=1)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--twin", action="store_true", help="run the grid on the digital twin instead")
    args = ap.parse_args()

    grid = GRIDS[args.experiment](args.reps)
    if args.twin:
        run_twin(args.experiment, grid)
        return
    i, n = (int(x) for x in args.shard.split("/"))
    mine = [cfg for j, cfg in enumerate(grid) if j % n == i]
    ns, port = SLOTS[args.slot]
    plants = {plant_of(c) for c in mine} or {"fast"}
    assert len(plants) == 1, "one plant variant per shard"
    slot = Slot(ns, port, **PLANTS[plants.pop()])
    slot.up()
    if args.experiment.startswith("e5"):
        import keda
        keda.run_grid(slot, mine, DATA / args.experiment)
        return
    out_dir = DATA / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.experiment} shard {i}/{n} on {ns}: {len(mine)} runs", flush=True)
    for cfg in mine:
        path = out_dir / f"{cfg.run_id}.jsonl"
        if path.exists() and '"type": "end"' in path.read_text():
            print("skip", cfg.run_id, flush=True)
            continue
        t0 = time.time()
        run(slot, cfg, path)
        print(f"done {cfg.run_id} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
