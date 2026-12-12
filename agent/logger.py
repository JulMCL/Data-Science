import json
import time
import uuid
from pathlib import Path

# Appends a JSON object per line to the run's log files
class RunLogger:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex[:12]
        self.trace_path = self.output_dir / "llm_trace.jsonl"
        self.decision_path = self.output_dir / "decision_log.jsonl"

        # Each run starts with empty logs
        self.trace_path.write_text("", encoding="utf-8")
        self.decision_path.write_text("", encoding="utf-8")

    def _write(self, path, kind, record):
        entry = {"run_id": self.run_id, "ts": time.time(), "kind": kind, **record}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")

    # Just one line per model request/response/rejection/limit response
    def trace(self, kind, **record):
        self._write(self.trace_path, kind, record)

    # Just one line per decision
    def decision(self, kind, **record):
        self._write(self.decision_path, kind, record)