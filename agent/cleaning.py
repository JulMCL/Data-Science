import json
import numpy as np
import pandas as pd
from pathlib import Path

from agent.settings import RANGE_BOUNDS, DATE_FORMAT, GENRE_ALIASES_PATH

# Drops exact duplicate rows
def deduplication(df):
    df = df.drop_duplicates(keep="first")
    return df

# Lowercase, trim and collapse spaces/hyphens into one space
def normalise_genre(s:pd.Series) -> pd.Series:
    return (s.astype("string").str.lower().str.strip().str.replace(r"[\s\-]+", " ", regex=True))

# Replaces each value with the most common non-null value for its series_id
def mode_per_series(values: pd.Series, ids: pd.Series) -> pd.Series:
    first_mode = lambda s: s.mode().iloc[0] if s.notna().any() else pd.NA
    return ids.map(values.groupby(ids).agg(first_mode))

# Load the genre alias file
def load_genre_aliases(alias_file) -> tuple[dict, dict]:
    path = Path(alias_file)

    if not path.exists():
        return {}, {
            "status": "missing", 
            "path": str(path.resolve())
        }

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Genre alias file is not valid JSON: {path}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Genre alias file msut be a JSON object of name pairs: {path}")

    normal = lambda xs: normalise_genre(pd.Series(list(xs))).to_list()
    aliases = dict(zip(normal(raw), normal(raw.values())))

    return aliases, {"status": "loaded", "path": str(path.resolve())}

def clean_shows(df: pd.DataFrame, alias_file: str = GENRE_ALIASES_PATH) -> tuple[pd.DataFrame, dict]:
    df = df.copy()

    # For titles, tackle whitespaces and casing
    df["series_title"] = df["series_title"].str.strip().str.lower()

    # For watch_hours, handle negative values
    df["watch_hours"] = df["watch_hours"].abs()

    # For completion rate, handle values out of range
    df.loc[(df["completion_rate"] > 1) & (df["completion_rate"] <= 10), "completion_rate"] = np.nan
    condition = (df["completion_rate"] > 10) & (df["completion_rate"] <= 100)
    df.loc[condition, "completion_rate"] = df.loc[condition, "completion_rate"] / 100 
    df.loc[(df["completion_rate"] > 100) & (df["completion_rate"] < 0), "completion_rate"] = np.nan

    # Check if same title is used by different series_ids (flagged)
    ids_per_title = df.groupby("series_title")["series_id"].unique()
    duplicate_titles = ids_per_title[ids_per_title.map(len) > 1].apply(list).to_dict()

    # For genres, normalise them
    aliases, alias_info = load_genre_aliases(alias_file)

    genre = normalise_genre(df["primary_genre"]).replace(aliases)
    df["primary_genre"] = mode_per_series(genre, df["series_id"])

    series_per_genre = df.groupby("primary_genre")["series_id"].nunique()

    # Review dictionary
    check = {
        "duplicate_titles_across_series": duplicate_titles,
        "genres_held_by_one_series": series_per_genre[series_per_genre == 1].index.tolist(),
        "alias_file": alias_info
    }

    return df, check

# Generic safe rule: values outside the documented range become missing
def out_of_range_cleaning(df, skip=("watch_hours", "completion_rate")):
    df = df.copy()
    counts = {}

    for col, (low, high) in RANGE_BOUNDS.items():
        if col in skip:
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        bad = (num < low) | (num > high) | (df[col].notna() & num.isna())
        counts[col] = int(bad.sum())
        df.loc[bad, col] = np.nan

    return df, counts

# For dates, normalise such that they use the same format, and change non-Monday dates to Mondays
def adjust_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["week_start"], format=DATE_FORMAT, errors="coerce")
    
    df["week_start"] = (parsed - pd.to_timedelta(parsed.dt.day_of_week, unit="D")).dt.strftime(DATE_FORMAT)
    
    return df

def _cells_changed(a: pd.Series, b: pd.Series) -> int:
    a = a.astype("object").where(a.notna(), "<NA>")
    b = b.astype("object").where(b.notna(), "<NA>")
    return int((a != b).sum())

def deterministic_pass(df, alias_file=GENRE_ALIASES_PATH):
    log = {"rows_in": int(len(df))}

    d1 = deduplication(df)
    log["exact_duplicates_dropped_before_cleaning"] = int(len(df) - len(d1))

    d2, review = clean_shows(d1, alias_file)
    log["series_title_cells_changed"] = _cells_changed(d1["series_title"], d2["series_title"])
    log["primary_genre_cells_changed"] = _cells_changed(d1["primary_genre"], d2["primary_genre"])
    log["watch_hours_cells_changed"] = _cells_changed(d1["watch_hours"], d2["watch_hours"])
    log["completion_rate_cells_changed"] = _cells_changed(d1["completion_rate"], d2["completion_rate"])

    d2, range_counts = out_of_range_cleaning(d2)
    log["out_of_range_set_to_missing"] = range_counts

    d3 = adjust_dates(d2)
    log["dates_changed"] = _cells_changed(d2["week_start"], d3["week_start"])

    d4 = deduplication(d3)
    log["duplicates_dropped_after_cleaning"] = int(len(d3) - len(d4))
    log["rows_out"] = int(len(d4))
    log["review"] = review      # Flags, not changes
    log["missing_after_cleaning"] = {c: int(n) for c, n in d4.isna().sum().items() if n > 0}
    log["missing_policy"] = ("Missing values are kept as missing during cleaning")

    return d4, log