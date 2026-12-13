import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import gateway
from agent.logger import RunLogger

logger = RunLogger(ROOT / "outputs" / "try_qwen")
gateway.reset_budget(logger=logger)

evidence = ("negative_watch_hours: 5 rows (0.18% of rows). "
            "Median abs(watch_hours) of those rows divided by next_week_watch_hours = 0.98.")
menu = {"negative_watch_hours": ["take_absolute_value", "set_to_nan"]}
default = gateway.default_reply({"negative_watch_hours": "set_to_nan"})

t = time.time()
result = gateway.call_model("cleaning", evidence, menu, default)
print(result)
print("seconds:", round(time.time() - t, 1), "| calls used:", gateway.CALLS_MADE)