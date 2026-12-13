import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.modelling import LAG_COLUMNS, add_lags, baseline_predict, select_features, time_split

TARGET = "next_week_watch_hours"


def make_data(n_weeks=10):
    weeks = pd.date_range("2025-01-06", periods=n_weeks, freq="7D").strftime("%Y-%m-%d")
    rows = []
    for series in ("S1", "S2"):
        for i, week in enumerate(weeks):
            rows.append({
                "series_id": series, "territory": "MT", "service": "StreamWave",
                "week_start": week, "watch_hours": 100.0 + i,
                "following_week_buzz": 5.0,
                TARGET: 101.0 + i if i < n_weeks - 1 else np.nan,
            })
    return pd.DataFrame(rows)


SCHEMA = {
    "columns": [
        {"name": "series_id", "available_as_of": "static"},
        {"name": "territory", "available_as_of": "static"},
        {"name": "service", "available_as_of": "static"},
        {"name": "week_start", "available_as_of": "at_week_start"},
        {"name": "watch_hours", "available_as_of": "at_week_end"},
        {"name": "following_week_buzz", "available_as_of": "after_week"},
        {"name": TARGET, "available_as_of": "after_week"},
    ],
    "primary_key": ["series_id", "territory", "service", "week_start"],
    "column_roles": {},
    "model_task": {"target": TARGET},
}


def test_buzz_is_never_a_feature():
    features, excluded = select_features(add_lags(make_data()), SCHEMA)
    assert "following_week_buzz" not in features
    assert "following_week_buzz" in excluded
    assert TARGET not in features


def test_test_weeks_are_after_train_weeks():
    train, test = time_split(make_data())
    assert train["week_start"].max() < test["week_start"].min()


def test_future_values_do_not_change_earlier_lags():
    df = make_data()
    changed = df.copy()
    cutoff = "2025-02-10"
    changed.loc[changed["week_start"] >= cutoff, "watch_hours"] = 999999.0

    earlier = df["week_start"] <= cutoff
    pd.testing.assert_frame_equal(add_lags(df).loc[earlier, LAG_COLUMNS],
                                  add_lags(changed).loc[earlier, LAG_COLUMNS])


def test_missing_week_gives_missing_lag():
    df = make_data()
    df = df[df["week_start"] != "2025-01-13"]  # remove the second week
    lagged = add_lags(df)
    assert lagged.loc[lagged["week_start"] == "2025-01-20", "watch_hours_lag1"].isna().all()


def test_baseline_equals_watch_hours():
    df = make_data()
    assert np.array_equal(baseline_predict(df), df["watch_hours"].to_numpy())


def test_missing_target_never_in_train_or_test():
    train, test = time_split(make_data())
    assert train[TARGET].notna().all()
    assert test[TARGET].notna().all()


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