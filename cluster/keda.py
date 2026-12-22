"""E5 (revision 1): the real KEDA redis-lists scaler, through the real HPA, on the
slow-start plant.

The harness only produces the load, injects the burst and records the plant; KEDA
and the HPA decide. The trace format is lab.run's, so cluster/analyze.py applies
unchanged. KEDA's trigger asks for ceil(queue / a) replicas, so the loop gain is
g = mu T / a with T the HPA sync period (set to 5 s on the cluster).

HPA behaviour: "fast" removes the stabilization windows and rate limits so the
HPA follows the trigger each sync (the configuration the analysis describes);
"defaults" leaves the HPA defaults (300 s scale-down window, scale-up limited to
max(100 %, 4 pods) per 15 s), the configuration most clusters run.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from lab import KUBECONFIG, RealClock, RunConfig, Slot

FAST_BEHAVIOR = {
    "scaleUp": {"stabilizationWindowSeconds": 0, "selectPolicy": "Max",
                "policies": [{"type": "Percent", "value": 900, "periodSeconds": 5},
                             {"type": "Pods", "value": 60, "periodSeconds": 5}]},
    "scaleDown": {"stabilizationWindowSeconds": 0, "selectPolicy": "Max",
                  "policies": [{"type": "Percent", "value": 100, "periodSeconds": 5}]},
}


def kubectl(*args: str, stdin: str | None = None, check: bool = True) -> str:
    env = dict(os.environ, KUBECONFIG=KUBECONFIG)
    p = subprocess.run(["kubectl", *args], input=stdin.encode() if stdin else None, env=env,
                       capture_output=True, check=False)
    if check and p.returncode != 0:
        raise RuntimeError(p.stderr.decode())
    return p.stdout.decode()


def scaled_object(ns: str, a: int, r_max: int, behavior: str) -> str:
    so = {
        "apiVersion": "keda.sh/v1alpha1", "kind": "ScaledObject",
        "metadata": {"name": "worker", "namespace": ns},
        "spec": {
            "scaleTargetRef": {"name": "worker"},
            "pollingInterval": 5, "cooldownPeriod": 300,
            "minReplicaCount": 1, "maxReplicaCount": r_max,
            "triggers": [{"type": "redis", "metadata": {
                "address": f"redis.{ns}.svc.cluster.local:6379", "listName": "jobs",
                "listLength": str(a), "activationListLength": "0"}}],
        },
    }
    if behavior == "fast":
        so["spec"]["advanced"] = {"horizontalPodAutoscalerConfig": {"behavior": FAST_BEHAVIOR}}
    return json.dumps(so)


def remove_scaler(ns: str) -> None:
    kubectl("-n", ns, "delete", "scaledobject", "worker", "--ignore-not-found", "--wait=true", check=False)
    for _ in range(60):
        if "keda-hpa-worker" not in kubectl("-n", ns, "get", "hpa", "-o", "name", check=False):
            return
        time.sleep(1)


def run_one(slot: Slot, cfg: RunConfig, out: Path) -> None:
    notes = json.loads(cfg.notes)
    a, behavior = int(notes["a"]), notes["hpa_behavior"]
    clock = RealClock()
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = out.open("w")

    def log(rec: dict) -> None:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

    log({"type": "config", **asdict(cfg), "policy_name": "keda", "ns": slot.ns, "started": clock.time()})
    remove_scaler(slot.ns)
    r_ss = int(round(cfg.arrival_rate / cfg.mu))
    slot.scale(0)
    slot.wait_workers(0)
    slot.reset()
    slot.push(cfg.setpoint)
    slot.scale(r_ss)
    slot.wait_workers(r_ss, timeout=180)
    producer = slot.start_load(cfg.arrival_rate)
    kubectl("apply", "-f", "-", stdin=scaled_object(slot.ns, a, cfg.r_max, behavior))
    time.sleep(cfg.T)

    t0 = clock.monotonic()
    prev_spec = None
    try:
        for i in range(cfg.warmup_steps + cfg.steps):
            k = i - cfg.warmup_steps
            target = t0 + i * cfg.T
            while clock.monotonic() < target:
                clock.sleep(min(0.05, target - clock.monotonic()))
            lateness = clock.monotonic() - target
            q, dn = slot.queue(), slot.done()
            spec, ready, running = slot.worker_status()
            if k == cfg.burst_step and cfg.burst:
                slot.push(cfg.burst)
            applied = spec if (prev_spec is not None and spec != prev_spec and k >= 0) else None
            prev_spec = spec
            log({"type": "step", "k": k, "t": clock.time(), "lateness": round(lateness, 4), "queue": q,
                 "done": dn, "spec": spec, "ready": ready, "running": running, "commanded": spec,
                 "decision": None, "applied": applied, "pushed": producer.pushed,
                 "lambda_true": cfg.arrival_rate, "lambda_hat": None})
    finally:
        producer.stop()
        producer.join(timeout=2)
        # read the HPA before the scaler is removed: KEDA deletes it with the ScaledObject
        hpa = kubectl("-n", slot.ns, "get", "hpa", "keda-hpa-worker", "-o", "json", check=False)
        remove_scaler(slot.ns)
        slot.scale(0)
        log({"type": "end", "ended": clock.time(), "hpa": json.loads(hpa) if hpa.strip() else None})
        fh.close()


def run_grid(slot: Slot, cfgs: list[RunConfig], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"e5 on {slot.ns}: {len(cfgs)} runs", flush=True)
    for cfg in cfgs:
        path = out_dir / f"{cfg.run_id}.jsonl"
        if path.exists() and '"type": "end"' in path.read_text():
            print("skip", cfg.run_id, flush=True)
            continue
        t0 = time.time()
        run_one(slot, cfg, path)
        print(f"done {cfg.run_id} in {time.time() - t0:.0f}s", flush=True)
