# tests/test_gateway.py
# AI-assistance disclosure: written by Claude (Anthropic) at my request, from my own
# agent/gateway.py. I reviewed it and ran it.
#
# Run from the project root:   python tests/test_gateway.py
# No pytest and no Ollama needed: stub clients take (prompt, schema, timeout) and return text.

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import gateway
from agent.gateway import AgentLimitError

MENU = {"negative_watch_hours": ["take_absolute_value", "set_to_nan"]}
DEFAULT = {"negative_watch_hours": {"choice": "set_to_nan", "explanation": "safe default"}}
EVIDENCE = "negative_watch_hours: 5 rows affected"


def reply(choice="take_absolute_value", explanation="sign error"):
    return json.dumps({"negative_watch_hours": {"choice": choice, "explanation": explanation}})


def make_client(replies):
    """Returns a client that gives the replies in order (an Exception item is raised)."""
    state = {"calls": 0}

    def client(prompt, schema, timeout):
        state["calls"] += 1
        item = replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client.state = state
    return client


def run(client, max_calls=12, timeout=60, stage_check=None):
    gateway.reset_budget(max_calls=max_calls, timeout=timeout)
    return gateway.call_model("cleaning", EVIDENCE, MENU, DEFAULT, client, stage_check)


def test_valid_reply():
    client = make_client([reply("take_absolute_value")])
    result = run(client)
    assert result["source"] == "llm"
    assert result["reply"]["negative_watch_hours"]["choice"] == "take_absolute_value"
    assert result["errors"] == []


def test_bad_json_then_valid():
    client = make_client(["not json", reply("set_to_nan")])
    result = run(client)
    assert result["source"] == "llm"
    assert result["attempts"] == 2


def test_off_menu_twice_falls_back():
    client = make_client([reply("delete_everything"), reply("delete_everything")])
    result = run(client)
    assert result["source"] == "fallback"
    assert result["reply"] == DEFAULT


def test_client_error_falls_back():
    client = make_client([RuntimeError("down"), RuntimeError("down")])
    result = run(client)
    assert result["source"] == "fallback"
    assert result["reply"] == DEFAULT


def test_stage_check_rejects():
    client = make_client([reply(), reply()])
    result = run(client, stage_check=lambda r: "rejected")
    assert result["source"] == "fallback"


def test_call_limit_raises():
    client = make_client(["not json", reply()])
    try:
        run(client, max_calls=1)
    except AgentLimitError:
        assert client.state["calls"] == 1  # the retry was refused
        return
    raise AssertionError("expected AgentLimitError")


def test_deadline_raises():
    client = make_client([reply()])
    try:
        run(client, timeout=0)
    except AgentLimitError:
        assert client.state["calls"] == 0  # the model was never called
        return
    raise AssertionError("expected AgentLimitError")


def test_ungrounded_number_is_flagged():
    client = make_client([reply(explanation="about 77 rows")])
    result = run(client)
    assert result["ungrounded_numbers"] == ["77"]


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)