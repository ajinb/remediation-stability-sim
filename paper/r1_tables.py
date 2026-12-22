"""Revision-1 results: every number the revised article reports for E1b, E1c, E2b,
E5, E6, E3c, E3d and the extended E3b, computed from the traces.

    python paper/r1_tables.py --data data --out <generated dir>

Writes r1_results.json plus the LaTeX rows. Quantities marked "post hoc" in the
JSON were not part of the pre-registration (data/twin/R1-PREREGISTRATION.md).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "cluster", "paper"):
    sys.path.insert(0, str(ROOT / sub))
import analyze  # noqa: E402
import identify  # noqa: E402
import r1_verdict  # noqa: E402
import tables  # noqa: E402
import theory as th  # noqa: E402

MODELS = {"claude-haiku-4-5": "Haiku 4.5", "claude-sonnet-5": "Sonnet 5"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def quantile(xs, q):
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def notes(cfg):
    return json.loads(cfg["notes"]) if cfg.get("notes") else {}


def run_row(p: Path) -> dict:
    m, v = analyze.metrics(p), r1_verdict.verdict(p)
    cfg, X, y = identify.design(p)
    f = identify.fit(X, y, cfg["T"]) if len(y) >= 8 else None
    row = {**{k: m[k] for k in ("run_id", "policy", "gain", "L", "notes", "settled", "settle_steps",
                                "undershoot", "queue_empty_steps", "pod_seconds_excess", "envelope_rate",
                                "replica_changes", "max_lateness_s", "tail_amplitude")},
           "decays": v["decays"], "ratio": v["ratio"], "late_p2p": v["late_p2p"], "ident": f}
    if f:
        row["kappa"] = f["mu_eff"] / cfg["mu"]
    return row


def frontier(data: Path) -> dict:
    """E1 (September) and E1b (boundary) under one rule, by L and margin."""
    cells = defaultdict(list)
    for exp in ("e1", "e1b"):
        for p in sorted((data / exp).glob("*.jsonl")):
            r = run_row(p)
            r["exp"] = exp
            phi, g, L = r["ident"]["phi"], r["gain"], r["L"]
            # post hoc: the limit for this run's own identified lag and plant gain
            lim = th.g_star_numeric(L, min(max(phi, 0.0), 0.99)) / r["kappa"]
            r["margin_identified"] = g / lim
            r["agrees_identified"] = r["decays"] == (r["margin_identified"] < 1)
            cells[(L, r["notes"]["margin"])].append(r)
    twin = {}
    for p in (data / "twin" / "e1b").glob("*.jsonl"):
        v = r1_verdict.verdict(p)
        twin.setdefault(v["cell"], []).append(v["decays"])
    out = []
    for (L, m), rs in sorted(cells.items()):
        t = twin.get(f"e1b-L{L}-m{m}")
        out.append({"L": L, "margin": m, "gain": rs[0]["gain"], "exp": rs[0]["exp"],
                    "rho": th.spectral_radius(rs[0]["gain"], L, 0.3),
                    "decays": sum(r["decays"] for r in rs), "n": len(rs),
                    "settled": sum(r["settled"] for r in rs),
                    "ratio": [r["ratio"] for r in rs], "envelope": med(r["envelope_rate"] for r in rs),
                    "margin_identified": [round(r["margin_identified"], 3) for r in rs],
                    "agrees_identified": sum(r["agrees_identified"] for r in rs),
                    "twin_decays": None if t is None else sum(t) * 2 > len(t), "runs": rs})
    def score(sel):
        k = sum(c["decays"] if c["margin"] < 1 else c["n"] - c["decays"] for c in sel)
        n = sum(c["n"] for c in sel)
        return {"right": k, "n": n, "wilson95": wilson(k, n)}
    e1b = [c for c in out if c["exp"] == "e1b"]
    summary = {"limit_phi0.3_all": score(out), "limit_phi0.3_e1": score([c for c in out if c["exp"] == "e1"]),
               "limit_phi0.3_e1b": score(e1b),
               "twin_e1b_cells": [sum((c["decays"] * 2 > c["n"]) == c["twin_decays"] for c in e1b), len(e1b)],
               "limit_e1b_cells": [sum((c["decays"] * 2 > c["n"]) == (c["margin"] < 1) for c in e1b), len(e1b)],
               "posthoc_identified_runs": [sum(c["agrees_identified"] for c in out), sum(c["n"] for c in out)],
               "posthoc_identified_e1b_runs": [sum(c["agrees_identified"] for c in e1b), sum(c["n"] for c in e1b)],
               "max_lateness_e1b": max(r["max_lateness_s"] for c in e1b for r in c["runs"])}
    return {"cells": out, "summary": summary}


def grouped(data: Path, exp: str) -> dict:
    cells = defaultdict(list)
    for p in sorted((data / exp).glob("*.jsonl")):
        r = run_row(p)
        cells[r["run_id"].rsplit("-r", 1)[0]].append(r)
    twin = r1_verdict.cells(data / "twin" / exp)
    out = {}
    for c, rs in cells.items():
        out[c] = {"decays": sum(r["decays"] for r in rs), "n": len(rs), "settled": sum(r["settled"] for r in rs),
                  "settle_periods": med(r["settle_steps"] for r in rs), "ratio": [r["ratio"] for r in rs],
                  "late_p2p": [r["late_p2p"] for r in rs],
                  "undershoot": st.mean(r["undershoot"] for r in rs),
                  "empty": st.mean(r["queue_empty_steps"] for r in rs),
                  "pod_s": st.mean(r["pod_seconds_excess"] for r in rs), "notes": rs[0]["notes"],
                  "gain": rs[0]["gain"], "twin_decays": twin.get(c, {}).get("decays"),
                  "max_lateness_s": max(r["max_lateness_s"] for r in rs)}
    return out


def e5_detail(data: Path) -> dict:
    out = {}
    for p in sorted((data / "e5").glob("*.jsonl")):
        cfg, steps = analyze.load(p)
        steps = [s for s in steps if s["k"] >= 0]
        late = steps[-30:]
        out[cfg["run_id"]] = {
            "late_queue": [min(s["queue"] for s in late), max(s["queue"] for s in late)],
            "late_spec": [min(s["spec"] for s in late), max(s["spec"] for s in late)],
            "peak_spec": max(s["spec"] for s in steps),
            "empty_late": sum(s["queue"] == 0 for s in late),
            "changes_late": sum(a["spec"] != b["spec"] for a, b in zip(late, late[1:])),
            "spec_every_10": [s["spec"] for s in steps][::10], "queue_every_10": [s["queue"] for s in steps][::10]}
    return out


def tracking(p: Path) -> float:
    """Mean |backlog error| from the start of the load change to the end of the run."""
    cfg, steps = analyze.load(p)
    e = [abs(s["queue"] - cfg["setpoint"]) for s in steps if s["k"] >= cfg["load_start"]]
    return sum(e) / len(e)


def e6(data: Path) -> dict:
    out = {}
    for p in sorted((data / "e6").glob("*.jsonl")):
        cell = p.stem.rsplit("-r", 1)[0]
        t = data / "twin" / "e6" / p.name
        r = out.setdefault(cell, {"cluster": [], "twin": [], "empty": [], "tail": []})
        r["cluster"].append(tracking(p))
        r["twin"].append(tracking(t))
        m = analyze.metrics(p)
        r["empty"].append(m["queue_empty_steps"])
        r["tail"].append(m["mean_abs_error_tail"])
    return out


def probes(data: Path) -> dict:
    srcs = {"cli": [data / "e3a" / s / "probe.jsonl" for s in ("haiku", "sonnet")],
            "api": [data / "e3c" / "api-original.jsonl"], "api-reworded": [data / "e3d" / "api-neutral.jsonl"]}
    out = {}
    for name, paths in srcs.items():
        rows = [json.loads(l) for p in paths for l in p.read_text().splitlines()]
        for m in MODELS:
            mine = [r for r in rows if r["model"] == m]
            ok = [r for r in mine if r["ok"]]
            lat = [r["wall_s"] for r in ok]
            d = {"calls": len(mine), "ok": len(ok), "lat_median": st.median(lat), "lat_p90": quantile(lat, .9),
                 "lat_max": max(lat), "tokens_median": st.median(r["usage"]["output_tokens"] for r in ok)}
            for T in (5, 30):
                for pend in (False, True):
                    sel = [r for r in ok if r["input"]["T"] == T and bool(r["input"].get("pending")) == pend]
                    g = [r["g_eff"] for r in sel]
                    hmin = 2 / math.pi * (d["lat_median"] + 2 + T)
                    d[f"T{T}-{'pend' if pend else 'none'}"] = {
                        "n": len(sel), "g_median": st.median(g), "g_min": min(g), "g_max": max(g),
                        "H_median": st.median([T / x for x in g if x > 0]), "H_min": hmin,
                        "nonpositive": sum(x <= 0 for x in g),
                        "below_min_H": sum(x > 0 and T / x < hmin for x in g),
                        "stacked": sum(pend and r["replicas"] > r["input"]["pending"] for r in sel),
                        "cut": sum(pend and r["replicas"] < r["input"]["pending"] for r in sel)}
            out[f"{name}|{m}"] = d
    return out


def closed_loop(data: Path) -> dict:
    cells, pulses = defaultdict(list), defaultdict(list)
    for p in sorted((data / "e3b").glob("*.jsonl")):
        m = tables.e3b_metrics(p)
        recs = [json.loads(l) for l in p.read_text().splitlines()]
        cfg = recs[0]
        backend = "api" if m["run_id"].startswith("e3b-api") else "cli"
        dec = [r for r in recs if r["type"] == "decision" and r.get("ok")]
        t0 = next(r for r in recs if r["type"] == "burst")["t"]
        m["tokens_median"] = med((r.get("usage") or {}).get("output_tokens") for r in dec)
        # decisions that left the replica count where it was (stateless) / at steady state (pulse)
        r_ss = round(cfg["lam"] / cfg["mu"])
        ref = (lambda r: r["obs"]["spec"]) if cfg["condition"] == "stateless" else (lambda r: r_ss)
        m["no_change"] = sum(r["replicas"] == ref(r) for r in dec)
        smp = [r for r in recs if r["type"] == "sample" and cfg["duration"] - 100 <= r["t"] - t0 <= cfg["duration"]]
        tail = [r["queue"] - cfg["target"] for r in smp]
        m["tail_mean"], m["tail_empty_s"] = sum(tail) / len(tail), sum(r["queue"] == 0 for r in smp)
        key = f"{backend}|{cfg['model']}|{cfg['condition']}"
        cells[key].append(m)
        if cfg["condition"] == "pulse":
            for i, r in enumerate(dec):
                e = r["obs"]["queue"] - cfg["target"]
                if abs(e) > 20:                        # inside the band the share is noise
                    share = (cfg["mu"] * r["replicas"] - cfg["lam"]) * r["hold_seconds"] / e
                    pulses[f"{backend}|{cfg['model']}"].append({"run": m["run_id"], "i": i, "e": e,
                                                               "r": r["replicas"], "hold": r["hold_seconds"],
                                                               "share": share})
    agg = {k: {"settled": sum(r["settled"] for r in v), "n": len(v),
               "decisions": st.median(r["decisions"] for r in v), "latency": st.median(r["latency_median"] for r in v),
               "tokens": st.median(r["tokens_median"] for r in v), "min_error": st.median(r["min_error"] for r in v),
               "pod_s": st.median(r["excess_pod_s"] for r in v), "tail_amp": st.median(r["tail_amplitude"] for r in v),
               "tail_mean": [round(r["tail_mean"], 1) for r in v], "tail_empty_s": [r["tail_empty_s"] for r in v],
               "decisions_total": sum(r["decisions"] for r in v), "no_change_total": sum(r["no_change"] for r in v),
               "failed": sum(r["failed"] for r in v), "runs": v} for k, v in cells.items()}
    ps = {}
    for b in ("cli", "api"):
        xs = [x for k, v in pulses.items() if k.startswith(b) for x in v]
        first = [x["share"] for x in xs if x["i"] == 0]
        ps[b] = {"n": len(xs), "min": min(x["share"] for x in xs), "max": max(x["share"] for x in xs),
                 "outside_0_2": sum(not 0 < x["share"] < 2 for x in xs),
                 "wrong_sign": sum(x["share"] <= 0 for x in xs), "over_2": sum(x["share"] >= 2 for x in xs),
                 "first": [min(first), max(first)], "n_first": len(first)}
    return {"cells": agg, "pulse_share_posthoc": ps, "pulses": pulses}


def sim(data: Path) -> dict:
    """Summaries of analysis/r1_studies.py used in the text."""
    s4 = json.loads((data / "r1sim" / "s4_feedforward.json").read_text())
    agg = defaultdict(list)
    for r in s4:
        agg[f"{r['controller']}|{r['load']}|{r['estimate']}"].append(r)
    out = {k: {"settled": sum(r["settled"] for r in v), "n": len(v),
               "tail_mean": st.mean(r["mean_error_tail"] for r in v),
               "tail_abs": st.mean(r["mean_abs_error_tail"] for r in v),
               "period_per_decision": 70 / st.mean(max(1, r["decisions"]) for r in v)} for k, v in agg.items()}
    s3 = json.loads((data / "r1sim" / "s3_cooldown.json").read_text())["twin"]
    cd = defaultdict(list)
    for r in s3:
        cd[r["cell"]].append(r)
    return {"s4": out, "s3": {k: {"settled": sum(r["settled"] for r in v), "n": len(v),
                                  "settle": med(r["settle_steps"] for r in v)} for k, v in cd.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"frontier": frontier(data), **{x: grouped(data, x) for x in ("e1c", "e2b", "e5")},
           "e5_detail": e5_detail(data), "e6": e6(data), "probes": probes(data),
           "closed_loop": closed_loop(data), "sim": sim(data), "constructs": construct_rows(data),
           "s6": json.loads((data / "r1sim" / "s6_pulse_offset.json").read_text()),
           "s2b": json.loads((data / "r1sim" / "s2b_horizon_rule.json").read_text())}
    (out / "r1_results.json").write_text(json.dumps(res, indent=1))
    write_rows(res, out)


def construct_rows(data: Path) -> list[dict]:
    """E2 (September host) and E2b (second host) with the v1 settling rule."""
    out = []
    for exp, order in (("e2", ["baseline-g1", "cooldown-g1-h4", "margin-half", "fastest-gopt", "predictor-g1",
                               "pulse-gated-g1"]),
                       ("e2b", ["cooldown-g1-h4", "cooldown-g0.167-h4", "pulse-gated-g1"])):
        for name in order:
            ps = sorted((data / exp).glob(f"{exp}-{name}-r*.jsonl"))
            ms = [analyze.metrics(p) for p in ps]
            tdir = data / "twin" if exp == "e2" else data / "twin" / "e2b"
            tw = [analyze.metrics(p) for p in sorted(tdir.glob(f"{exp}-{name}-r*.jsonl"))]
            tws = [t["settle_steps"] for t in tw if t["settled"]]
            sts = [m["settle_steps"] for m in ms if m["settled"]]
            out.append({"exp": exp, "name": name, "gain": ms[0]["gain"], "settled": sum(m["settled"] for m in ms),
                        "n": len(ms), "periods": st.mean(sts) if sts else None,
                        "undershoot": round(st.mean(m["undershoot"] for m in ms)),
                        "empty": st.mean(m["queue_empty_steps"] for m in ms),
                        "pod_s": st.mean(m["pod_seconds_excess"] for m in ms),
                        "ops": st.mean(tables.scale_ops(p) for p in ps),
                        "twin": st.mean(tws) if len(tws) * 2 > len(tw) else None})
    return out


def write_rows(res: dict, out: Path) -> None:
    F = tables.fmt

    def dump(name, lines):
        (out / name).write_text("\n".join(l + " \\\\" for l in lines) + "\n")

    # frontier grid: L by margin
    by = {(c["L"], c["margin"]): c for c in res["frontier"]["cells"]}
    lines = []
    for L in (1, 2, 3, 5):
        row = [str(L)]
        for m in (0.6, 0.85, 0.95, 1.05, 1.15, 1.5):
            c = by[(L, m)]
            k = c["settled"] if c["exp"] == "e1" else c["decays"]
            row.append(f"{k}/{c['n']} ({F(c['envelope'], 2)})")
        lines.append(" & ".join(row))
    dump("table_frontier_rows.tex", lines)
    dump("table_e1b_rows.tex", [
        f"{c['L']} & {c['margin']:.2f} & {c['gain']:.3f} & {c['rho']:.3f} & {'decays' if c['margin'] < 1 else 'sustains'} & "
        f"{'decays' if c['twin_decays'] else 'sustains'} & {c['decays']}/{c['n']} & {min(c['ratio']):.2f}--{max(c['ratio']):.2f} & "
        f"{F(c['envelope'], 3)} & {min(c['margin_identified']):.2f}--{max(c['margin_identified']):.2f}"
        for c in res["frontier"]["cells"] if c["exp"] == "e1b"])
    names = {"baseline-g1": "Every-step, full correction", "cooldown-g1-h4": "Cooldown, full correction",
             "cooldown-g0.167-h4": "Cooldown, gain sized to the hold", "margin-half": "Gain at half the limit",
             "fastest-gopt": "Fastest-settling gain", "predictor-g1": "Predictor", "pulse-gated-g1": "Event-gated pulse"}
    cond = {"baseline-g1": ("$g\\kappa<\\gstar(L)=0.445$", "nothing"), "margin-half": ("$g\\kappa<\\gstar(L)$", "delay (estimate)"),
            "fastest-gopt": ("$g\\kappa<\\gstar(L)$", "delay (estimate)"), "predictor-g1": ("$0<\\kappa<2$ at $g=1$", "delay (exact)"),
            "pulse-gated-g1": ("$|1-g\\kappa|<1$", "when effect is visible"),
            "cooldown-g1-h4": ("$hg\\kappa<2$", "time in force $h$"),
            "cooldown-g0.167-h4": ("$hg\\kappa<2$", "time in force $h$")}
    dump("table_constructs_rows.tex", [
        f"{names[r['name']]}{'$^{b}$' if r['exp'] == 'e2b' else ''} & {cond[r['name']][0]} & {cond[r['name']][1]} & {r['gain']:.3g} & {r['settled']}/{r['n']} & {F(r['periods'], 1)} & "
        f"{r['undershoot'] or 0:.0f} & {r['pod_s']:.0f} & {r['ops']:.1f} & {F(r['twin'], 0) if r['twin'] is not None else 'no'}"
        for r in res["constructs"]])
    lines = []
    for exp, keys in (("e1c", ["e1c-m0.65", "e1c-m0.9", "e1c-m1.1", "e1c-m1.4"]), ("e5", ["e5-a5", "e5-a4", "e5-a3", "e5-a2"])):
        for k in keys:
            c = res[exp][k]
            g = c["gain"] if exp == "e1c" else c["notes"]["g"]
            lab = "Harness, slow start" if exp == "e1c" else f"KEDA, $a={c['notes']['a']}$"
            lines.append(f"{lab} & {g:.2f} & {c['notes']['margin']:.2f} & {'decays' if c['twin_decays'] else 'sustains'} & "
                         f"{c['decays']}/{c['n']} & {min(c['late_p2p'])}--{max(c['late_p2p'])}")
    dump("table_realistic_rows.tex", lines)
    lines = []
    cn = {"proportional-0.5x": "Half the limit", "pulse-g1": "Event-gated pulse", "pi-tuned": "Tuned PI"}
    for c, nm in cn.items():
        for l in ("ramp", "sine"):
            r = res["e6"][f"e6-{c}-{l}-ewma"]
            f2 = lambda xs: ", ".join(f"{x:.1f}" for x in xs)
            lines.append(f"{nm} & {l} & {f2(r['cluster'])} & {f2(r['twin'])}")
    dump("table_e6_rows.tex", lines)
    lines = []
    cn = {"proportional-0.5x": "Half the limit", "pulse-g1": "Event-gated pulse", "predictor-g1": "Predictor", "pi-tuned": "Tuned PI"}
    for c, nm in cn.items():
        for l in ("step", "ramp", "sine"):
            cells = [res["sim"]["s4"][f"{c}|{l}|{e}"] for e in ("exact", "bias-0.2", "bias+0.2", "ewma")]
            lines.append(f"{nm} & {l} & " + " & ".join(f"{x['settled']}/{x['n']} ({x['tail_abs']:.0f})" for x in cells))
    dump("table_s4_rows.tex", lines)
    dump("table_s6_rows.tex", [f"{r['dead_time']} & {r['r0']} & {r['cycle']:.1f} & {r['predicted']:.1f} & {r['measured']:.1f}"
                               for r in res["s6"]])
    # probes
    rn = {"cli": "CLI", "api": "API", "api-reworded": "API, reworded"}
    lines = []
    for key, d in res["probes"].items():
        route, m = key.split("|")
        cells = " & ".join(f"{d[c]['g_median']:.2f} [{d[c]['g_min']:.2f}, {d[c]['g_max']:.2f}]"
                           for c in ("T5-none", "T5-pend", "T30-none", "T30-pend"))
        np_ = d["T5-pend"]["n"] + d["T30-pend"]["n"]
        lines.append(f"{rn[route]} & {MODELS[m]} & {d['lat_median']:.1f} / {d['lat_p90']:.1f} & {d['tokens_median']:.0f} & {cells} & "
                     f"{d['T5-pend']['stacked'] + d['T30-pend']['stacked']} / {d['T5-pend']['cut'] + d['T30-pend']['cut']} of {np_}")
    dump("table_probe_rows.tex", lines)
    lines, runs = [], []
    order = [(b, m, c) for b in ("cli", "api") for m in MODELS for c in ("stateless", "pulse")]
    for b, m, c in order:
        d = res["closed_loop"]["cells"][f"{b}|{m}|{c}"]
        xs = res["closed_loop"]["pulses"].get(f"{b}|{m}", []) if c == "pulse" else []
        bad = f"{sum(not 0 < x['share'] < 2 for x in xs)}/{len(xs)}" if c == "pulse" else "--"
        lines.append(f"{b.upper()} & {MODELS[m]} & {c} & {d['settled']}/{d['n']} & {d['decisions']:.0f} & "
                     f"{100 * d['no_change_total'] / d['decisions_total']:.0f} & {d['latency']:.1f} & {d['tokens']:.0f} & "
                     f"{d['min_error']:.0f} & {d['tail_amp']:.0f} & {d['pod_s']:.0f} & {bad}")
        for r in d["runs"]:
            runs.append(f"{b.upper()} & {MODELS[m]} & {c} & {int(r['run_id'][-1]) + 1} & {r['decisions']} & {r['no_change']} & "
                        f"{r['scale_ops']} & {r['latency_median']:.1f} & {'yes' if r['settled'] else 'no'} & {F(r['settle_s'], 0)} & "
                        f"{r['min_error']:.0f} & {r['tail_mean']:.0f} & {r['tail_amplitude']:.0f} & {r['excess_pod_s']:.0f}")
    dump("table_closed_rows.tex", lines)
    dump("table_closed_runs_rows.tex", runs)


if __name__ == "__main__":
    main()
