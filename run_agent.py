import argparse
import json
import sys
import time
from pathlib import Path

from agent.cleaning import deterministic_pass
from agent.loader import loader
from agent.logger import RunLogger
from agent.profiling import profile_data
from agent.gateway import reset_budget
from agent.repairs import run_repairs
from agent.modelling import run_modelling
from agent.reporting import write_run_info, write_summary

def parse_args():
    p = argparse.ArgumentParser(description="Data Science Agent")
    p.add_argument("--input", required=True, help="path to the data CSV")
    p.add_argument("--schema", required=True, help="path to the schema.json")
    p.add_argument("--output", required=True, help="output directory")

    return p.parse_args()

def main():
    started = time.time()
    args = parse_args()
    out = Path(args.output)
    logger = RunLogger(out)
    status, stop_reason, audit, metrics = "completed", None, {}, None

    try:
        df, schema = loader(args.input, args.schema)
        rows_in = int(len(df))
        evidence = profile_data(df, schema)
        cleaned, clean_log = deterministic_pass(df)
        audit = {"rows_before": rows_in, "rows_after": int(len(cleaned)), 
                "profile_before": evidence, "cleaning": clean_log}
        logger.decision("deterministic cleaning", source="rule", observed=evidence, outcome=clean_log)

        reset_budget(logger=logger)
        cleaned = run_repairs(cleaned, logger)
        audit["rows_after"] = int(len(cleaned))

        cleaned.to_csv(out / "cleaned_data.csv", index=False)
        (out / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

        try:
            metrics = run_modelling(cleaned, schema, out, logger)
        except Exception as exc:
            status = "partial"
            stop_reason = f"modelling failed: {type(exc).__name__}: {exc}"
            logger.decision("modelling", source="rule", outcome=stop_reason)

        print(f"Done: {len(df)} rows in, {len(cleaned)} rows out. Outputs in {out}")
        return 0

    except Exception as exc:
        status = "failed"
        stop_reason = f"{type(exc).__name__}: {exc}"
        print(f"Error: {stop_reason}", fil=sys.stderr)
        return 1

    finally:
        write_summary(out, audit, metrics, status, stop_reason)
        write_run_info(out, args, logger, status, started, stop_reason)

if __name__ == "__main__":
    sys.exit(main())