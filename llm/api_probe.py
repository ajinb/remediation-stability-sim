"""E3c / E3d (revision 1): the E3a probe through the Messages API directly.

E3c answers R1.6a: the v1 latencies were measured through a command-line agent
harness at its default effort, so part of them is harness overhead. Here the
same 16 scenarios go straight to the API, at the lowest reasoning setting each
model accepts (Sonnet 5: effort "low"; Haiku 4.5 takes no effort parameter and
runs without extended thinking by default), with JSON-schema structured output.
Latency is client wall time per request, plus time to first token measured on a
streamed request.

E3d answers R1.6c: one reworded prompt (variant "neutral") that drops the agent
framing and the "you will be called again" cue and states only the goal and the
plant facts.

    python llm/api_probe.py --variant original --reps 2 --out data/e3c
    python llm/api_probe.py --variant neutral  --reps 2 --out data/e3d

Credentials: ANTHROPIC_API_KEY (or an `ant auth login` profile) in the caller's
environment; nothing is read from or written to files.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import SYSTEM, g_eff, render, scenarios  # noqa: E402

SCHEMA = {"type": "object",
          "properties": {"replicas": {"type": "integer"}, "rationale": {"type": "string"}},
          "required": ["replicas", "rationale"], "additionalProperties": False}

NEUTRAL_SYSTEM = ("You set the replica count of a Kubernetes Deployment of queue workers. "
                  "Respond with the requested JSON only.")


def render_neutral(s: dict) -> str:
    lines = [
        f"Goal: keep the job backlog close to {s['target']} jobs over time.",
        f"Backlog now: {s['queue']} jobs.",
        f"Jobs arrive at {s['lam']:.1f} per second; each worker completes {s['mu']:.2f} per second.",
        (f"Workers: {s['replicas']} running." if not s.get("pending") else
         f"Workers: {s['replicas']} running and {s['pending'] - s['replicas']} starting "
         f"(spec {s['pending']}, set {s['pending_age']} s ago)."),
        f"Allowed replicas: {s['r_min']} to {s['r_max']}. New workers start about {s['startup']} s after a change.",
        f"The replica count is reviewed every {s['T']} seconds.",
        "What replica count should be set now?",
    ]
    return "\n".join(lines)


MODEL_OPTS = {
    "claude-haiku-4-5": {},                                  # no effort parameter on Haiku 4.5
    "claude-sonnet-5": {"effort": "low"},
}


def call(client: anthropic.Anthropic, model: str, system: str, user: str, schema: dict = SCHEMA) -> dict:
    output_config = {"format": {"type": "json_schema", "schema": schema}, **MODEL_OPTS.get(model, {})}
    rec: dict = {"t_start": time.time()}
    t0 = time.monotonic()
    ttft = None
    try:
        with client.messages.stream(model=model, max_tokens=2048, system=system,
                                    messages=[{"role": "user", "content": user}],
                                    output_config=output_config) as stream:
            for event in stream:
                if ttft is None and event.type == "content_block_delta" and event.delta.type == "text_delta":
                    ttft = time.monotonic() - t0
            msg = stream.get_final_message()
    except anthropic.RateLimitError as exc:
        return {**rec, "ok": False, "error": str(exc)[:300], "api_error_status": 429}
    except anthropic.AuthenticationError as exc:
        return {**rec, "ok": False, "error": str(exc)[:300], "api_error_status": 401}
    except anthropic.APIStatusError as exc:
        return {**rec, "ok": False, "error": str(exc)[:300], "api_error_status": exc.status_code}
    except anthropic.APIConnectionError as exc:
        return {**rec, "ok": False, "error": str(exc)[:300]}
    rec.update(wall_s=time.monotonic() - t0, ttft_s=ttft, stop_reason=msg.stop_reason,
               usage=msg.usage.model_dump(), model_served=msg.model, request_id=getattr(msg, "_request_id", None))
    if msg.stop_reason != "end_turn":
        return {**rec, "ok": False, "error": f"stop_reason {msg.stop_reason}"}
    text = next(b.text for b in msg.content if b.type == "text")
    rec.update(ok=True, structured=json.loads(text))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-haiku-4-5,claude-sonnet-5")
    ap.add_argument("--variant", choices=["original", "neutral"], default="original")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    system, rend = (SYSTEM, render) if args.variant == "original" else (NEUTRAL_SYSTEM, render_neutral)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trace = out / f"api-{args.variant}.jsonl"
    done = {json.loads(l)["key"] for l in trace.read_text().splitlines()} if trace.exists() else set()
    jobs = [(m, i, s, rep) for m in args.models.split(",") for i, s in enumerate(scenarios()) for rep in range(args.reps)]
    random.Random(13).shuffle(jobs)
    client = anthropic.Anthropic(max_retries=0)       # a retry would hide latency; failures are logged instead
    n = 0
    with trace.open("a") as fh:
        for model, i, s, rep in jobs:
            key = f"{model}|{i}|{rep}|{args.variant}"
            if key in done:
                continue
            res = call(client, model, system, rend(s))
            rec = {"key": key, "model": model, "scenario": i, "rep": rep, "variant": args.variant,
                   "options": MODEL_OPTS.get(model, {}), "input": s, "system": system, "prompt": rend(s),
                   **{k: v for k, v in res.items() if k != "structured"}}
            if res.get("ok"):
                r = int(res["structured"]["replicas"])
                rec.update(replicas=r, rationale=res["structured"].get("rationale"), g_eff=g_eff(s, r))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            status = f"g_eff={rec['g_eff']:.2f}" if rec.get("ok") else f"ERR {str(rec.get('error'))[:80]}"
            print(f"[{n}] {model} sc{i} rep{rep} wall={res.get('wall_s', 0):.2f}s {status}", flush=True)
            if not res.get("ok") and res.get("api_error_status") in (401, 403, 429):
                print("stopping: auth or rate limit", flush=True)
                break
            if args.limit and n >= args.limit:
                break
            time.sleep(0.5)


if __name__ == "__main__":
    main()
