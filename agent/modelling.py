import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.gateway import AgentLimitError, call_model, default_reply

TARGET = "next_week_watch_hours"
KEY = ["series_id", "territory", "service"]
CATEGORICAL = ["territory", "service", "primary_genre"]
LAG_COLUMNS = ["watch_hours_lag1", "watch_hours_lag2", "watch_hours_mean3"]
OPTIONS = ["hgb_minimal", "hgb_full", "ridge_minimal", "ridge_full"]
SEED = 2026
TOLERANCE = 1.10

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
    columns = features + LAG_COLUMNS if option.endswith("full") else ["watch_hours"] + LAG_COLUMNS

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

def run_modelling(df, schema, output_dir, logger, client=None):
    global TARGET
    TARGET = schema.get("model_task", {}).get("target", TARGET)

    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    def finish(metrics):
        (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
        return metrics

    # Prepare and split
    rows_in = len(df)
    df = df.dropna(subset=["week_start"])
    df = add_lags(df)
    train, test = time_split(df)

    if train is None:
        logger.decision("model_choice", source="rule",
                        outcome="skipped: fewer than 8 weeks with a target value")
        return finish({"status": "skipped", "reason": "fewer than 8 weeks with a target value"})

    # Features allowed by the schema
    features, excluded = select_features(df, schema)
    excluded = {c: why for c, why in excluded.items() if c not in LAG_COLUMNS}

    # Evidence from training weeks only
    maes, n_valid = inner_validation(train, features)
    best = min(OPTIONS, key=lambda o: maes[o])
    evidence = "\n".join(
        [f"{o}: validation MAE {maes[o]:.2f}" for o in OPTIONS]
        + [f"baseline (previous week hours): validation MAE {maes['baseline']:.2f}",
           f"validation rows: {n_valid}"]
    )

    # Menu, default and guard
    menu = {"model_choice": OPTIONS}
    defaults = {"model_choice": best}

    def stage_check(reply):
        choice = reply["model_choice"]["choice"]
        if maes[choice] > TOLERANCE * maes[best]:
            return f"'{choice}' is more than 10% worse than '{best}' on validation, pick another option"
        return None

    # Ask the model
    extra = {} if client is None else {"client": client}

    try:
        result = call_model("modelling", evidence, menu, default_reply(defaults),
                            stage_check=stage_check, **extra)
    except AgentLimitError as exc:
        result = {"reply": default_reply(defaults), "source": "fallback", "errors": [str(exc)]}

    choice = result["reply"]["model_choice"]["choice"]

    # Refit on all training rows, predict the test weeks
    test = test.dropna(subset=["watch_hours"])

    if len(test) == 0:
        logger.decision("model_choice", source="rule", outcome="skipped: no test rows with watch_hours")
        return finish({"status": "skipped", "reason": "no test rows with watch_hours"})

    prediction = fit_predict(choice, train, test, features)
    base = baseline_predict(test)
    model_scores = score(test[TARGET], prediction)
    base_scores = score(test[TARGET], base)
    beats = model_scores["mae"] < base_scores["mae"]

    # Outputs
    out = test[KEY + ["week_start", TARGET]].copy()
    out["baseline_prediction"] = base
    out["model_prediction"] = prediction
    out.to_csv(results_dir / "predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(test[TARGET], base, s=8, alpha=0.4, label="baseline (previous week)")
    ax.scatter(test[TARGET], prediction, s=8, alpha=0.6, label=f"model ({choice})")
    lim = [float(test[TARGET].min()), float(test[TARGET].max())]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlabel("actual next week watch hours")
    ax.set_ylabel("predicted")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "actual_vs_predicted.png", dpi=120)
    plt.close(fig)

    metrics = {
        "status": "ok", "target": TARGET, "chosen_option": choice, "default_option": best,
        "model": model_scores, "baseline": base_scores, "beats_baseline": bool(beats),
        "train_rows": int(len(train)), "test_rows": int(len(test)), "rows_in": int(rows_in),
        "train_weeks": [train["week_start"].min(), train["week_start"].max()],
        "test_weeks": [test["week_start"].min(), test["week_start"].max()],
        "inner_validation_mae": maes, "features_used": features + (LAG_COLUMNS if choice.endswith("full") else []),
        "excluded_features": excluded,
    }

    logger.decision(
        "model_choice", source=result["source"], observed=evidence, choice=choice, default=best,
        differs_from_default=choice != best,
        explanation=result["reply"]["model_choice"]["explanation"],
        errors=result.get("errors"), ungrounded_numbers=result.get("ungrounded_numbers", []),
        outcome={"test_mae": model_scores["mae"], "baseline_mae": base_scores["mae"], "beats_baseline": bool(beats)},
    )
    
    return finish(metrics)