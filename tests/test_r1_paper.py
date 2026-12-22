"""Revision-1 paper tables: the numbers the manuscript quotes, recomputed from the traces."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    out = tmp_path_factory.mktemp("gen")
    subprocess.run([sys.executable, str(ROOT / "paper" / "r1_tables.py"), "--data", str(ROOT / "data"), "--out", str(out)],
                   check=True, capture_output=True)
    return json.loads((out / "r1_results.json").read_text())


def test_frontier_counts(res):
    s = res["frontier"]["summary"]
    assert (s["limit_phi0.3_e1b"]["right"], s["limit_phi0.3_e1b"]["n"]) == (21, 24)
    assert s["limit_e1b_cells"] == [7, 8] and s["twin_e1b_cells"] == [7, 8]


def test_constructs(res):
    got = {(r["exp"], r["name"]): (r["settled"], r["n"]) for r in res["constructs"]}
    assert got[("e2b", "cooldown-g0.167-h4")] == (2, 2)
    assert got[("e2b", "cooldown-g1-h4")] == got[("e2", "cooldown-g1-h4")] == (0, 2)


def test_keda(res):
    assert [res["e5"][f"e5-a{a}"]["decays"] for a in (5, 4, 3, 2)] == [1, 2, 3, 0]


def test_closed_loop(res):
    c = res["closed_loop"]["cells"]
    settled = lambda b, k: sum(v["settled"] for key, v in c.items() if key.startswith(b) and key.endswith(k))
    assert (settled("cli", "pulse"), settled("cli", "stateless")) == (8, 1)
    assert settled("api", "pulse") == settled("api", "stateless") == 0
    xs = [x["share"] for k, v in res["closed_loop"]["pulses"].items() if k.startswith("api") for x in v]
    assert (sum(x <= 0 for x in xs), sum(x >= 2 for x in xs), len(xs)) == (4, 9, 37)


def test_probe_stacking(res):
    n = {k: v["T5-pend"]["stacked"] + v["T30-pend"]["stacked"] for k, v in res["probes"].items()}
    assert (n["cli|claude-haiku-4-5"], n["api|claude-haiku-4-5"], n["api-reworded|claude-haiku-4-5"]) == (2, 12, 14)


def test_pulse_offset_matches_prediction(res):
    assert all(abs(r["measured"] - r["predicted"]) <= 0.16 * abs(r["predicted"]) for r in res["s6"])
