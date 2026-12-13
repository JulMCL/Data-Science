import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.gateway import AgentLimitError, call_model, default_reply, ungrounded_numbers
from agent.settings import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
TARGET = "next_week_watch_hours"
KEY = ["series_id", "territory", "service"]
CATEGORICAL = ["territory", "service", "primary_genre"]
LAG_COLUMNS = ["watch_hours_lag1", "watch_hours_lag2", "watch_hours_mean3"]
OPTIONS = ["hgb_minimal1", "hgb_full", "ridge_minimal", "ridge_full"]

# Returns the feature columns and a dict of excluded columns with reasons (for the audit)
def select_features(df, schema):
    times = {c["name"]: c.get("available_as_of") for c in schema["columns"]}
    untrusted = schema.get("column_roles", {}).get("untrusted_text", [])

    features, excluded = [], {}
    for col in df.columns:
        if col == TARGET:
            excluded[col] = "target"
        elif col in ("record_id", "series_id"):
            excluded[col] = "identifier"
        elif col in untrusted:
            excluded[col] = "untrusted text"
        elif col.endswith("_flag") or col == "week_start":
            excluded[col] = "repair flag or raw date"
        elif times.get(col) not in ("static", "at_week_start", "at_week_end"):
            excluded[col] = "not known at prediction time"
        elif col not in CATEGORICAL and not pd.api.types.is_numeric_dtype(df[col]):
            excluded[col] = "free text"
        else:
            features.append(col)
    return features, excluded

# Adds watch_hours from one and two weeks before, and a mean of the previous weeks
def add_lags(df):
    df = df.copy()
    df["week"] = pd.to_datetime(df["week_start"])

    for k in (1, 2, 3):
        # Move each row k weeks forward, then match it to the row for that week
        old = df[KEY + ["week", "watch_hours"]].drop_duplicates(KEY + ["week"])
        old = old.assign(week=old["week"] + pd.Timedelta(weeks=k))
        old = old.rename(columns={"watch_hours": f"watch_hours_lag{k}"})
        df = df.merge(old, on=KEY + ["week"], how="left")

    df["watch_hours_mean3"] = df[[f"watch_hours_lag{k}" for k in (1, 2, 3)]].mean(axis=1)
    return df.drop(columns=["week", "watch_hours_lag3"])

def split_by_week(df, test_share):
    weeks = sorted(df["week_start"].unique())
    first_test = weeks[-max(1, round(len(weeks) * test_share))]
    train = df[df["week_start"] < first_test]
    test = df[df["week_start"] >= first_test]
    assert train["week_start"].max() < test["week_start"].min()
    return train, test

# Returns train and test
def time_split(df, test_share=0.20):
    df = df.dropna(subset=[TARGET])
    if df["week_start"].nunique() < 8:
        return None, None
    return split_by_week(df, test_share)

# Builds one model
def fit_predict(option, train, test, features):
    columns = features if option.endswith("full") else ["watch_hours"] + LAG_COLUMNS

    # One-hot encode together so train and test get the same columns
    X = pd.get_dummies(pd.concat([train, test])[columns])

    if option.startswith("ridge"):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    else:
        model = HistGradientBoostingRegressor(random_state=2026)

    model.fit(X.iloc[:len(train)], train[TARGET])  # fitted on training rows only
    return model.predict(X.iloc[len(train):])

def baseline_predict(df):
    return df["watch_hours"].to_numpy()

# Returns MAE, RMSE, R^2
def score(y, pred):
    return {"mae": mean_absolute_error(y, pred),
            "rmse": root_mean_squared_error(y, pred),
            "r2": r2_score(y, pred)}

# Splits the training weeks again and returns the MAE of each option and of the baseline
def inner_validation(train, features):
    fit, valid = split_by_week(train, 0.25)
    valid = valid.dropna(subset=["watch_hours"])  # the baseline needs a value

    maes = {o: score(valid[TARGET], fit_predict(o, fit, valid, features))["mae"] for o in OPTIONS}
    maes["baseline"] = score(valid[TARGET], baseline_predict(valid))["mae"]
    return maes, len(valid)