"""Closed-loop LLM harness: the API back end uses the same prompt text and fields."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
import closed_loop as cl  # noqa: E402


def test_api_schema_drops_only_max_length():
    for schema in (cl.SCHEMA, cl.PULSE_SCHEMA):
        out = cl.without_max_length(schema)
        assert out["required"] == schema["required"]
        assert out["properties"].keys() == schema["properties"].keys()
        assert "maxLength" not in str(out)
    assert "maxLength" in str(cl.SCHEMA)          # the v1 schema is left as it was


def test_cli_backend_is_the_v1_call(monkeypatch):
    seen = {}
    monkeypatch.setattr(cl.claude_cli, "call", lambda *a, **k: seen.update(a=a, k=k) or {"ok": True})
    cl.make_caller("cli", "m", None)("user text", cl.SCHEMA)
    assert seen["a"] == (cl.SYSTEM, "user text", cl.SCHEMA)
    assert seen["k"] == {"model": "m", "effort": None}


def test_api_backend_passes_prompt_and_schema(monkeypatch):
    import api_probe
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    seen = {}
    monkeypatch.setattr(api_probe, "call", lambda c, m, s, u, sch: seen.update(m=m, s=s, u=u, sch=sch) or {"ok": True})
    cl.make_caller("api", "m", None)("user text", cl.PULSE_SCHEMA)
    assert (seen["m"], seen["s"], seen["u"]) == ("m", cl.SYSTEM, "user text")
    assert "hold_seconds" in seen["sch"]["properties"]
