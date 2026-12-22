# Revision 1: pre-registered predictions (fixed 2026-12-20, before any cluster run)

Twin runs: `STABILITY_DATA=data python cluster/experiments.py <exp> --twin --reps N`
(e1b, e1c, e5 with 3 reps; e2b, e6 with 2). Same grids, harness and trace format
as the cluster; the twin is the v1 digital twin (mu 0.97 jobs/s, 3 % per-pod
jitter, start lag 1.8 s, stop lag 1.0 s, plus 5-10 s uniform start-up for the
slow plant).

**Verdict rule** (`analysis/r1_verdict.py`): a run DECAYS when the peak-to-peak
backlog error over its last 30 steps is under half that over steps 5-34 after
the burst; otherwise it SUSTAINS. Cell verdict = majority of repetitions. For the
sine-load cells of E6 the rule does not apply (the load itself oscillates); those
cells are judged on mean absolute tracking error against the twin.

**Analytic predictions** (margins are relative to them):

| Grid | Limit used | Value |
|---|---|---|
| E1b | g*(L, phi = 0.3), as in v1 E1 | L = 1, 2, 3, 5 |
| E1c | equal mixture of start lag (6.8-11.8 s) and stop lag (1.0 s), sensor delay 1 | g* = 0.735 (start-lag only: 0.476) |
| E5 | same mixture, sensor delay 0; g = mu T / a | g* = 1.768, so a* = 2.74 |

**Twin verdicts:**

| Cell | Twin | Cell | Twin |
|---|---|---|---|
| e1b L1 m0.95 | DECAYS | e1b L1 m1.05 | DECAYS (ratio 0.43-0.49, marginal) |
| e1b L2 m0.95 | DECAYS | e1b L2 m1.05 | SUSTAINS |
| e1b L3 m0.95 | DECAYS | e1b L3 m1.05 | SUSTAINS |
| e1b L5 m0.95 | SUSTAINS (ratio 0.66-0.69) | e1b L5 m1.05 | SUSTAINS |
| e1c m0.65 | DECAYS | e1c m0.9 | DECAYS |
| e1c m1.1 | SUSTAINS | e1c m1.4 | SUSTAINS |
| e5 a5 (margin 0.55) | DECAYS | e5 a4 (0.69) | DECAYS |
| e5 a3 (0.91) | SUSTAINS (2 of 3; one run decays) | e5 a2 (1.37) | SUSTAINS |
| e2b cooldown g = 1/6, h 4 | DECAYS | e2b cooldown g = 1, h 4 | SUSTAINS |
| e2b pulse g = 1 | DECAYS | | |

The twin does not model the HPA's default stabilization window and rate
limits, so its `e5 a3-defaults` prediction equals `e5 a3`; the analysis expects
the defaults to slow the loop and is reported as an observation, not a test.

Where the twin and the analytic limit disagree (e1b L1 m1.05 and L5 m0.95, both
within 5 % of the limit), the cluster result is reported against both.

## Note added 2026-12-22, before any E1b, E1c or E5 run

Grids, gains, predictions and the verdict rule above are unchanged.

- **Host check.** `cluster/calibrate.py` on a GitHub-hosted runner gives 1.006 jobs/s
  per worker at 10 and 25 workers, scale-up lag 2.76 s and scale-down lag 1.51 s. The
  v1 host gave 0.983 / 1.020 jobs/s, 2.82 s and 1.55 s. The v1 plant constants are kept.
- **phi depends on the size of the scaling step.** Fitted per run on the v1 E1 traces
  (`cluster/identify.py`), phi ranges from -0.08 to 0.45: near 0 where replica changes
  are small, higher in most runs with large ones. The two short smoke runs on the new
  host (small changes) give 0.04, in line with v1.
- **Consequence for E1b.** The limits use phi = 0.3, as in v1. For phi = 0 the limit is
  higher, and the 1.05 cells sit at 0.97 (L = 1), 0.97 (L = 2), 0.99 (L = 3) and 1.00
  (L = 5) of it. Results will be reported against both limits.
