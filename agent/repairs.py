import numpy as np

from agent.gateway import AgentLimitError, call_model, default_reply

# Maximum row change (to restrict an option from breaking the data)
MAX_CHANGE = 0.10

# ----- Detect issues -----
def bad_watch_hours(df):
    return df["watch_hours"] < 0

def bad_completion_rate(df):
    return (df["completion_rate"] < 0) | (df["completion_rate"] > 1)

def completion_bands(df):
    rate = df["completion_rate"]

    return {
        "over 1 and up to 10": (rate > 1) & (rate <= 10),
        "over 10 and up to 100": (rate > 10) & (rate <= 100),
        "below 0 or over 100": (rate < 0) | (rate > 100)
    }

# ----- Build evidence -----
def watch_hours(df):
    bad = bad_watch_hours(df)
    count = int(bad.sum())
    median = (df["watch_hours"] >= 0).median()
    ratio = df.loc[bad, "watch_hours"].abs().median() / median

    return (
        f"negative_watch_hours: {count} rows, share {count / len(df):.4f}"
        f"\nMedian of valid values is {median:.2f}"
        f"\nMedian size of the negative values, relative to the valid mediean is {ratio:.2f}"
    )

def completion_rate(df):
    count = int(bad_completion_rate(df).sum())
    rate = df["completion_rate"]
    median = rate[(rate >= 0) & (rate <= 1)].median()

    text = (
        f"completion_rate_out_of_range: {count} rows, share {count / len(df):.4f}"
        f"Median of valid values us {median:.2f}"
    )

    bands = completion_bands(df)
    for name, mask in bands.items():
        text += f"Rows {name}: {int(mask.sum())}"

    percent = bands["over 10 and up to 100"]
    if percent.any():
        ratio = (rate[percent] / 100).median() / median
        text += f"The corrected median is {ratio:.2f}"

    return text

# ----- Appliers -----
def flip_sign(df):
    df = df.copy()
    bad = bad_watch_hours(df)
    df.loc[bad, "watch_hours"] = df.loc[bad, "watch_hours"].abs()
    return df, int(bad.sum())

def watch_hours_to_missing(df):
    df = df.copy()
    bad = bad_watch_hours(df)
    df.loc[bad, "watch_hours"] = np.nan
    return df, int(bad.sum())

def keep_watch_hours(df):
    df = df.copy()
    df["watch_hours_flag"] = bad_watch_hours(df)
    return df, 0

def fix_by_band(df):
    df = df.copy()
    bad = bad_completion_rate(df)
    bands = completion_bands(df)
    percent = bands["over 10 and up to 100"]

    df.loc[percent, "completion_rate"] = df.loc[percent, "completion_rate"] / 100
    df.loc[bad & ~percent, "completion_rate"] = np.nan
    return df, int(bad.sum())

def completion_rate_to_missing(df):
    df = df.copy()
    bad = bad_completion_rate(df)
    df.loc[bad, "completion_rate"] = np.nan
    return df, int(bad.sum())

def keep_completion_rate(df):
    df = df.copy()
    df["completion_rate_flag"] = bad_completion_rate(df)
    return df, 0

# ----- Menu and Defaults -----
ISSUES = {
    "negative_watch_hours": {
        "detect": bad_watch_hours,
        "evidence": watch_hours,
        "default": "set_missing",
        "options": {
            "flip_sign": flip_sign,
            "set_missing": watch_hours_to_missing,
            "keep_and_flag": keep_watch_hours,
        },
    },
    "completion_rate_out_of_range": {
        "detect": bad_completion_rate,
        "evidence": completion_rate,
        "default": "fix_by_band",
        "options": {
            "fix_by_band": fix_by_band,
            "set_missing": completion_rate_to_missing,
            "keep_and_flag": keep_completion_rate,
        },
    },
}

def breaks_guardrail(df, issue, option):
    _, changed = ISSUES[issue]["options"][option](df)
    return changed > MAX_CHANGE * len(df)

def pick_default(df, issue):
    default = ISSUES[issue]["default"]
    if breaks_guardrail(df, issue, default):
        return "keep_and_flag"
    return default

# ----- Run the checks -----
def run_repairs(df, logger):
    found = [name for name, info in ISSUES.items() if info["detect"](df).any()]

    if not found:
        logger.decision("repairs", source="rule", outcome="no rows effected, meaning no model call")
        return df

    evidence = "\n".join(ISSUES[issue]["evidence"](df) for issue in found)
    menu = {issue: list(ISSUES[issue]["options"]) for issue in found}
    defaults = {issue: pick_default(df, issue) for issue in found}

    # ----- Reject any choice that would break the guardrails -----
    def stage_check(reply):
        for issue in found:
            choice = reply[issue]["choice"]
            if breaks_guardrail(df, issue, choice):
                return f"'{choice}' for {issue} would change too many rows, pick another option"
        return None

    try:
        result = call_model("repairs", evidence, menu, default_reply(defaults),
                            stage_check=stage_check)
    except AgentLimitError as exc:
        result = {"reply": default_reply(defaults), "source": "fallback", "errors": [str(exc)]}

    # ---------- 6. Apply, check the outcome and log ----------
    for issue in found:
        info = ISSUES[issue]
        choice = result["reply"][issue]["choice"]
        before = int(info["detect"](df).sum())

        df, changed = info["options"][choice](df)
        after = int(info["detect"](df).sum())

        # Keeping leaves the bad rows there, any other option should remove them all
        expected = before if choice == "keep_and_flag" else 0

        logger.decision(
            issue,
            source=result["source"],
            observed=evidence,
            choice=choice,
            default=defaults[issue],
            differs_from_default=choice != defaults[issue],
            explanation=result["reply"][issue]["explanation"],
            cells_changed=changed,
            outcome={"bad_before": before, "bad_after": after, "passed": after == expected},
        )

    return df