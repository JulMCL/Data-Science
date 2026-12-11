import json
import pandas as pd
from pathlib import Path

from agent.settings import REQUIRED_SCHEMA_KEYS

# Stop if the schema lacks a key the agent relies on
def check_schema_keys(schema: dict) -> None:
    missing = [k for k in REQUIRED_SCHEMA_KEYS if k not in schema]

    if missing:
        raise ValueError(f"Incorrect schema.json contents, missing keys: {missing}")

    task = schema["model_task"]
    if not isinstance(task, dict) or "target" not in task:
        raise ValueError("Unsupported schema.json: 'model_task' has no 'target'")

# Safely reads schema.json and a csv file, validating their existence and readability
# Also validates the presence of all the schema fields
def loader(csv_path, schema_path):
    csv_file = Path(csv_path)
    schema_file = Path(schema_path)

    # Checking the schema file
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")
    if not schema_file.is_file():
        raise ValueError(f"Schema path is not a file: {schema_file}")

    try:
        with schema_file.open("r", encoding="utf-8") as f:
            schema = json.load(f)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Schema file is not valid UTF-8: {schema_file}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Schema file contains invalid JSON {schema_file}: {exc}") from exc
    except OSError as exc:
        raise IOError(f"Unable to read schema file {schema_file}: {exc}") from exc

    if not isinstance(schema, dict):
        raise ValueError("schema.json content must be a JSON object")

    check_schema_keys(schema)

    # Checking for all the columns in the schema file
    mandatory_columns = [col["name"] for col in schema.get("columns", []) if "name" in col]
    if not mandatory_columns:
        raise ValueError("No column names found in schema.json")

    # Checking the csv file
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    if not csv_file.is_file():
        raise ValueError(f"CSV path is not a file: {csv_file}")

    try:
        df = pd.read_csv(csv_file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {csv_file}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV file could not be parsed {csv_file}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"CSV file encoding error ({csv_file}): {exc}") from exc
    except OSError as exc:
        raise IOError(f"Unable to read CSV file {csv_file}: {exc}") from exc

    # Checking the columns in the csv files
    missing_columns = [col for col in mandatory_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing mandatory columns: {missing_columns}")

    return df, schema