import pandas as pd

from agent.settings import NON_NEGATIVE_COLUMNS, RANGE_BOUNDS, DATE_FORMAT, CATEGORY_COLUMNS

def profile_data(df, schema):
    col_entries = [c for c in schema.get("columns", []) if isinstance(c, dict) and "name" in c]
    schema_cols = [c["name"] for c in col_entries]
    dtypes = {c["name"]: c.get("dtype", "") for c in col_entries}

    missing_columns = [c for c in schema_cols if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing mandatory columns: {missing_columns}")

    untrusted = set(schema.get("column_roles", {}).get("untrusted_text", []))
    cols = [c for c in schema_cols if c not in untrusted]

    evidence_numbers = {
        "row_count": int(len(df)),
        "exact_duplicates": int(df.duplicated().sum()),
        "missing_per_columns": {c: int(df[c].isna().sum()) for c in cols},
        "negative_values": {},
        "out_of_range_ratio": {},
        "non_monday_dates": {},
        "bad_format_dates": {},
        "inconsistent_categories": {},
    }

    for c in cols:
        s = df[c]
        dtype = dtypes.get(c, "")

        # (1) Negative values on numeric columns
        if c in NON_NEGATIVE_COLUMNS:
            num = pd.to_numeric(s, errors="coerce")
            evidence_numbers["negative_values"][c] = int((num.dropna() < 0).sum())

        # (2) Out-of-range ratios
        if c in RANGE_BOUNDS:
            low, high = RANGE_BOUNDS[c]
            num = pd.to_numeric(s, errors="coerce")
            if len(df) == 0:
                evidence_numbers["out_of_range_ratio"][c] = 0.0
            else:
                out = (num < low) | (num > high) | (s.notna() & num.isna())
                evidence_numbers["out_of_range_ratio"][c] = float(out.mean())

        # (3) Non-Monday dates
        if dtype == "date" or c == "week_start":
            raw = s.dropna().astype(str).str.strip()
            parsed = pd.to_datetime(raw, format=DATE_FORMAT, errors="coerce")

            # Values that do not match mm/dd/yyyy
            evidence_numbers["bad_format_dates"][c] = int(parsed.isna().sum())

            # Non-Monday dates
            valid = parsed.dropna()
            evidence_numbers["non_monday_dates"][c] = int((valid.dt.day_of_week != 0).sum())

        # (4) Category consistency
        if dtype == "category" or c in CATEGORY_COLUMNS:
            vals = s.dropna().astype(str)
            allowed = CATEGORY_COLUMNS.get(c)
            if allowed is not None:
                evidence_numbers["inconsistent_categories"][c] = int((~vals.isin(allowed)).sum())
            elif len(vals) > 0:
                top_val = vals.mode().iloc[0]
                evidence_numbers["inconsistent_categories"][c] = int((vals != top_val).sum())
            else:
                evidence_numbers["inconsistent_categories"][c] = 0

    return evidence_numbers