import json
import os
import re
import time
from pathlib import Path

# LLM access: these are changed from outside (environment), never in the code
LLM_PROVIDER = os.getenv("AGENT_LLM_PROVIDOER", "ollama")
LLM_MODEL = os.getenv("AGENT_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
LLM_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0"))
LLM_SEED = int(os.getenv("AGENT_SEED", "2026"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# Hard limits for one run
MAX_LLM_COUNTS = min(int(os.getenv("AGENT_MAX_LLM_CALLS", "12")), 12)
TIMEOUT_SECONDS = float(os.getenv("AGENT_TIMEOUT_SECONDS", "180"))

TRACE_FILE = Path("llm_trace.jsonl")

# State of the current run
CALLS_MADE = 0
DEADLINE = time.monotonic() + TIMEOUT_SECONDS

class AgentLimitError(Exception):
    """Raised when the LLM call budget is hit or the time is used up"""

# Add one JSONL event to llm_trace.jsonl
def log(kind: str, **record):
    entry = {"kind": kind, "ts": time.time(), **record}
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")

# Reset counter and time limit at the start of a run
def reset_budget(max_calls: int = MAX_LLM_COUNTS, timeout: float = TIMEOUT_SECONDS):
    global CALLS_MADE, DEADLINE
    CALLS_MADE = 0
    DEADLINE = time.monotonic() + timeout

# Build the prompt and JSON reply from the issue
def build_prompt_and_schema(stage: str, evidence: str, menu: dict, error_text: str | None = None):
    schema = {
        "type": "object",
        "properties": {
            issue: {
                "type": "object",
                "properties": {
                    "choice": {"type": "string", "enum": list(options)},
                    "explanation": {"type": "string"},
                },
                "required": ["choice", "explanation"],
                "additionalProperties": False,
            }
            for issue, options in menu.items()
        },
        "required": list(menu.keys()),
        "additionalProperties": False,
    }

    lines = [f"- {issue}: {options}" for issue, options in menu.items()]

    prompt = (
        f"Stage: {stage}\n"
        f"Evidence: \n{evidence}\n\n"
        f"Answer every issue below using only its allowed options: \n" + "\n".join(lines)
        + "\n\nRespond with a single JSON object matching the schema"
    )

    if error_text:
        prompt += f"\n\nYour previous reply failed validation: {error_text}\nReturn valid JSON"

    return prompt, schema

# Return (parsed_dict, None) if reply is valid, (None, error_description) if not
def validate(raw_text: str, menu: dict, stage_check=None) -> tuple[dict | None, str | None]:
    if "</think" in raw_text:
        raw_text = raw_text.rsplit("</think", 1)[-1].strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, "reply must be a JSON object"

    missing = set(menu.keys()) - set(data.keys())
    if missing:
        return None, f"missing issues: {sorted(missing)}"

    unknown = set(data.keys()) - set(menu.keys())
    if unknown:
        return None, f"unknown issues: {sorted(unknown)}"

    for issue, options in menu.items():
        entry = data[issue]
        if not isinstance(entry, dict) or "choice" not in entry or "explanation" not in entry:
            return None, f"issue '{issue}' must have 'choice' and 'explanation'"
        if entry["choice"] not in options:
            return None, f"{entry['choice']} is not in menu for '{issue}': {options}"

    if stage_check is not None:
        if problem := stage_check(data):
            return None, problem

    return data, None

# Numbers in the explanation of the model that do not appear in the evidence
def ungrounded_numbers(reply: dict, evidence: str) -> list[str]:
    evidence_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence))
    ungrounded = []

    for entry in reply.values():
        explanation = entry.get("explanation", "") if isinstance(entry, dict) else ""
        for num in re.findall(r"\b\d+(?:\.\d+)?\b", explanation):
            if num not in evidence_nums and num not in ungrounded:
                ungrounded.append(num)

    return ungrounded

# Default Ollama client
def default_ollama_client(prompt: str, schema: dict) -> str:
    from ollama import Client

    client = Client(host=OLLAMA_HOST, trust_env=False)
    res = client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        think=False,
        options={"temperature": LLM_TEMPERATURE, "seed": LLM_SEED},
    )

    return res.message.content

def call_model(
    stage: str,
    evidence: str,
    menu: dict,
    default_reply: dict,
    client=default_ollama_client,
    stage_check=None,
) -> tuple[dict, list[str]]:
    global CALLS_MADE
    error_text = None

    for attempt in (1, 2):
        # Guards 1 & 2: call counter and deadline
        if CALLS_MADE >= MAX_LLM_COUNTS:
            log("refused", stage=stage, reason="max_calls_exceeded", calls_made=CALLS_MADE)
            raise AgentLimitError(f"LLM call limit reached ({CALLS_MADE}/{MAX_LLM_COUNTS})")
        
        if time.monotonic() >= DEADLINE:
            log("refused", stage=stage, reason="deadline_exceeded")
            raise AgentLimitError("Run deadline exceeded")

        prompt, schema = build_prompt_and_schema(stage, evidence, menu, error_text)
        CALLS_MADE += 1

        try:
            raw_text = client(prompt, schema)
        except Exception as exc:
            error_text = f"client error: {exc}"
            log("attempt", stage=stage, attempt=attempt, status="client_error", error=error_text)
            continue

        parsed, error_text = validate(raw_text, menu, stage_check)
        if error_text is None:
            bad_nums = ungrounded_numbers(parsed, evidence)
            log(
                "attempt",
                stage=stage,
                attempt=attempt,
                status="ok",
                raw=raw_text,
                parsed=parsed,
                ungrounded_numbers=bad_nums,
            )
            return parsed, bad_nums

        log("attempt", stage=stage, attempt=attempt, status="invalid", raw=raw_text, error=error_text)

    log("fallback", stage=stage, reason=error_text, default=default_reply)
    
    return default_reply, []