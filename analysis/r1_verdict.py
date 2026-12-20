"""Pre-registered verdict rule for the revision-1 cluster cells (fixed 2026-12-20,
before any cluster run): a run DECAYS when the peak-to-peak backlog error over its
last 30 control steps is below half of that over steps 5-34 after the burst;
otherwise it SUSTAINS (grows or holds a limit cycle; actuator limits turn growth
into a cycle). A cell's verdict is the majority over its repetitions.

    python analysis/r1_verdict.py data/twin/e1b data/e1b ...
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def verdict(path: Path) -> dict:
    cfg, steps = None, []
    for line in path.open():
        r = json.loads(line)
        if r.get("type") == "config":
            cfg = r
        elif r.get("type") == "step" and r["k"] >= 0:
            steps.append(r)
    sp = cfg["setpoint"]
    e = [s["queue"] - sp for s in steps]
    b = cfg["burst_step"]
    early = e[b + 5:b + 35]
    late = e[-30:]
    p2p = lambda xs: (max(xs) - min(xs)) if xs else 0.0
    ratio = p2p(late) / max(1e-9, p2p(early))
    return {"run_id": cfg["run_id"], "cell": cfg["run_id"].rsplit("-r", 1)[0], "early_p2p": p2p(early),
            "late_p2p": p2p(late), "ratio": round(ratio, 3), "decays": ratio < 0.5}


def cells(folder: Path) -> dict:
    out = defaultdict(list)
    for p in sorted(folder.glob("*.jsonl")):
        v = verdict(p)
        out[v["cell"]].append(v)
    return {c: {"decays": sum(v["decays"] for v in vs) * 2 > len(vs),
                "runs": len(vs), "ratios": [v["ratio"] for v in vs]} for c, vs in out.items()}


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d)
        for c, v in cells(Path(d)).items():
            print(f"  {c:34} {'DECAYS ' if v['decays'] else 'SUSTAINS'} ratios {v['ratios']}")
