import argparse
import json
import sys
from pathlib import Path

from agent.cleaning import deterministic_pass
from agent.loader import loader
from agent.logger import RunLogger
from agent.profiling import profile_data
from agent.gateway import reset_budget
from agent.repairs import run_repairs
from agent.modelling import run_modelling

def parse_args():
    p = argparse.ArgumentParser(description="Data Science Agent")
    p.add_argument("--input", required=True, help="path to the data CSV")
    p.add_argument("--schema", required=True, help="path to the schema.json")
    p.add_argument("--output", required=True, help="output directory")

    return p.parse_args()

def main():
    args = parse_args()
    out = Path(args.output)
    logger = RunLogger(out)

    df, schema = loader(args.input, args.schema)
    evidence = profile_data(df, schema)

    cleaned, clean_log = deterministic_pass(df)

    reset_budget(logger=logger)
    cleaned = run_repairs(cleaned, logger)
    cleaned.to_csv(out / "cleaned_data.csv", index=False)
    metrics = run_modelling(df, schema, out, logger)

    audit = {
        "rows_before": int(len(df)),
        "rows_after": int(len(cleaned)),
        "profile_before": evidence,
        "cleaning": clean_log
    }

    (out / "data.audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

    logger.decision("deterministic cleaning", source="rule", observed=evidence, outcome=clean_log)

    print(f"Done: {len(df)} rows in, {len(cleaned)} rows out. Outputs in {out}")

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)