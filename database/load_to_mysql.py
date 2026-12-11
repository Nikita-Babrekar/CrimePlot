import argparse
import os
import sys

# Allow running as: python database/load_to_mysql.py ...
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

from database.db_connection import (
    create_database,
    create_table,
    execute_query,
    insert_crime_records,
)


DEFAULT_CSV = "data/cleaned_crime_data.csv"


def load_cleaned_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # Ensure expected columns exist
    required = [
        "ID",
        "Case Number",
        "Date",
        "Primary Type",
        "Description",
        "Location Description",
        "Arrest",
        "Domestic",
        "District",
        "Community Area",
        "Latitude",
        "Longitude",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Normalize types for DB insert
    df = df[required].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["ID", "Date"])
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["ID"])
    df["ID"] = df["ID"].astype(int)

    for col in ["Arrest", "Domestic"]:
        df[col] = df[col].fillna(False).astype(bool)

    for col in ["Primary Type", "Description", "Location Description", "District", "Community Area", "Case Number"]:
        df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()

    for col in ["Latitude", "Longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def cmd_init_db(args):
    create_database()
    create_table()
    print("Database and table are ready.")


def cmd_load_csv(args):
    csv_path = args.csv
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print(f"Loading CSV: {csv_path}")
    df = load_cleaned_csv(csv_path)
    if args.limit:
        df = df.head(args.limit)
        print(f"Limiting to first {len(df)} rows")

    print(f"Rows to insert/upsert: {len(df)}")
    create_database()
    create_table()
    insert_crime_records(df)
    print("Load complete.")


def cmd_summary(args):
    # quick DB summary (requires DB to be populated)
    queries = {
        "total_records": "SELECT COUNT(*) AS value FROM crime_records",
        "unique_categories": "SELECT COUNT(DISTINCT Primary_Type) AS value FROM crime_records",
        "districts": "SELECT COUNT(DISTINCT District) AS value FROM crime_records",
        "min_date": "SELECT MIN(Crime_Date) AS value FROM crime_records",
        "max_date": "SELECT MAX(Crime_Date) AS value FROM crime_records",
    }
    for name, q in queries.items():
        rows = execute_query(q)
        value = rows[0]["value"] if rows else None
        print(f"{name}: {value}")


def build_parser():
    parser = argparse.ArgumentParser(description="CrimePlot MySQL database setup and loader")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Create database and crime_records table")
    p_init.set_defaults(func=cmd_init_db)

    p_load = sub.add_parser("load-csv", help="Load cleaned CSV into MySQL (upsert)")
    p_load.add_argument("--csv", default=DEFAULT_CSV, help="Path to cleaned CSV")
    p_load.add_argument("--limit", type=int, default=None, help="Optional row limit for testing")
    p_load.set_defaults(func=cmd_load_csv)

    p_sum = sub.add_parser("summary", help="Show basic DB summary counts")
    p_sum.set_defaults(func=cmd_summary)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
