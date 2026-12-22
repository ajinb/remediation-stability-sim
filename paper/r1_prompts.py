"""Print the LLM prompts and schemas of E3a-E3d and E3b as LaTeX, from the code that sends them."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("llm", "cluster"):
    sys.path.insert(0, str(ROOT / d))


def constants(path: Path, names: set[str]) -> dict:
    """Evaluate literal module constants without importing the module (api_probe needs the SDK)."""
    import ast
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            ns: dict = {}
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)  # noqa: S102 - our own source
            out[node.name] = ns[node.name]
    return out


def esc(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"([{}&%$#_])", r"\\\1", s)
    return s.replace("`", r"\textasciigrave{}").replace('"', r"\textquotedbl{}")


def block(title: str, text: str) -> str:
    body = "\\\\\n".join(esc(line) for line in text.split("\n"))
    return (f"\\textbf{{{title}}}\n\\begin{{quote}}\\raggedright\\footnotesize\\ttfamily\n{body}\n\\end{{quote}}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import probe
    api = constants(ROOT / "llm" / "api_probe.py", {"NEUTRAL_SYSTEM", "render_neutral"})
    cl = constants(ROOT / "llm" / "closed_loop.py", {"SYSTEM", "SCHEMA", "PULSE_SCHEMA", "prompt"})
    plain = next(s for s in probe.scenarios() if s["excess"] == 100 and s["T"] == 5 and not s.get("pending"))
    pend = next(s for s in probe.scenarios() if s["excess"] == 100 and s["T"] == 5 and s.get("pending"))
    obs = {"queue": 245, "spec": 6, "running": 6}
    a = (obs, )
    kw = dict(lam=6.0, mu=0.97, target=150, r_min=1, r_max=45, r_ss=6)
    parts = [
        block("Probes E3a and E3c, system prompt.", probe.SYSTEM),
        block("E3a and E3c, user prompt, nothing in flight.", probe.render(plain)),
        block("E3a and E3c, user prompt, scale-up in flight.", probe.render(pend)),
        block("E3a and E3c, schema.", json.dumps(probe.SCHEMA)),
        block("Reworded probe E3d, system prompt.", api["NEUTRAL_SYSTEM"]),
        block("E3d, user prompt, scale-up in flight.", api["render_neutral"](pend)),
        block("Closed loop E3b, system prompt.", cl["SYSTEM"]),
        block("E3b, user prompt, stateless.", cl["prompt"](*a, "stateless", **kw)),
        block("E3b, user prompt, pulse.", cl["prompt"](*a, "pulse", **kw)),
        block("E3b, schema, pulse (the stateless schema omits the hold).", json.dumps(cl["PULSE_SCHEMA"])),
    ]
    Path(args.out).write_text("\n".join(parts))


if __name__ == "__main__":
    main()
