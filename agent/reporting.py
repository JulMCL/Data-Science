import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from agent import gateway

def file_sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()

def package_versions(names=("pandas", "numpy", "scikit-learn", "matplotlib", "ollama")):
    out = {}

    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"

    return out

def write_run_info(out, args, logger, status, started, stop_reason=None):
    info = {
        "run_id": logger.run_id,
        "status": status,
        "stop_reason": stop_reason,
        "input_file": Path(args.input).name,
        "input_sha256": file_sha256(args.input) if Path(args.input).is_file() else None,
        "schema_file": Path(args.schema).name,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "llm": gateway.model_info(),
        "llm_calls_made": gateway.CALLS_MADE,
        "llm_call_limit": gateway.MAX_CALLS,
        "timeout_seconds": gateway.TIMEOUT_SECONDS,
        "elapsed_seconds": round(time.time() - started, 1),
    }

    (Path(out) / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

def _read_decisions(out):
    path = Path(out) / "decision_log.jsonl"
    if not path.exists():
        return []
    
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

# A summary in plain language
def write_summary(out, audit, metrics, status, stop_reason=None):
    c = audit.get("cleaning", {})
    lines = ["What the agent did:", ""]

    if status != "completed":
        lines += [f"This run did not finish cleanly ({status}): {stop_reason}", ""]

    if audit.get("rows_before") is not None:
        lines += [
            "(A) Cleaning",
            f"The file had {audit.get('rows_before')} rows and {audit.get('rows_after')} remain after cleaning. "
            f"I removed {c.get('exact_duplicates_dropped_before_cleaning', 0)} exact duplicate rows and moved "
            f"{c.get('dates_changed', 0)} dates back to the Monday of their week. "
            "Missing values were left as missing, not guessed.\n",
        ]

    lines.append("(B) Choices the model made")

    for d in _read_decisions(out):
        if d.get("choice") is None:
            continue

        who = "the model" if d.get("source") == "llm" else "the safe default (the model was not used)"
        line = f"- *{d['kind']}*: {who} chose {d['choice']}"

        if d.get("differs_from_default"):
            line += f"This differs from my default, {d.get('default')}"
        if d.get("source") == "llm" and not d.get("ungrounded_numbers") and d.get("explanation"):
            line += f"Its reason: {d['explanation']}"

        lines.append(line)

    lines += ["", "(C) Predicting next week's watch hours"]

    if metrics and metrics.get("status") == "ok":
        m, b = metrics["model"], metrics["baseline"]
        verdict = "better than" if metrics["beats_baseline"] else "not better than"
        lines.append(
            f"I tested on {metrics['test_rows']} rows from {metrics['test_weeks'][0]} to "
            f"{metrics['test_weeks'][1]}, weeks the model never saw while training. "
            f"The `{metrics['chosen_option']}` model was off by {m['mae']:.1f} hours on average, "
            f"which is {verdict} simply repeating last week's hours ({b['mae']:.1f} hours). "
            f"Full scores are in results/metrics.json.")
    else:
        reason = metrics.get("reason") if metrics else "modelling did not run"
        lines.append(f"No model results this time: {reason}.")

    (Path(out) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")