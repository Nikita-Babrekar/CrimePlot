import os
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text


def get_mysql_config() -> dict:
    """Read MySQL config from env vars with local defaults.

    Environment variables:
      CRIMEPLOT_DB_HOST, CRIMEPLOT_DB_PORT, CRIMEPLOT_DB_USER,
      CRIMEPLOT_DB_PASSWORD, CRIMEPLOT_DB_NAME
    """
    return {
        "host": os.getenv("CRIMEPLOT_DB_HOST", "localhost"),
        "port": int(os.getenv("CRIMEPLOT_DB_PORT", "3306")),
        "user": os.getenv("CRIMEPLOT_DB_USER", "root"),
        "password": os.getenv("CRIMEPLOT_DB_PASSWORD", ""),
        "database": os.getenv("CRIMEPLOT_DB_NAME", "crimeplot"),
    }


def mysql_configured() -> bool:
    cfg = get_mysql_config()
    # password can be empty in some local setups, but host/user/db must exist
    return bool(cfg["host"] and cfg["user"] and cfg["database"])


@st.cache_resource(show_spinner=False)
def get_sqlalchemy_engine():
    cfg = get_mysql_config()
    password = quote_plus(cfg["password"] or "")
    # mysql+mysqlconnector uses mysql-connector-python (already in requirements)
    url = (
        f"mysql+mysqlconnector://{cfg['user']}:{password}@{cfg['host']}:{cfg['port']}/{cfg['database']}"
    )
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(show_spinner=False, ttl=300)
def load_table_df(table_name: str = "crime_records", limit: int | None = None) -> pd.DataFrame:
    engine = get_sqlalchemy_engine()
    query = f"SELECT * FROM {table_name}"
    if limit:
        query += f" LIMIT {int(limit)}"
    df = pd.read_sql(query, engine)
    if "Crime_Date" in df.columns:
        df["Crime_Date"] = pd.to_datetime(df["Crime_Date"], errors="coerce")
        # provide Date alias for compatibility with CSV-based analysis code
        if "Date" not in df.columns:
            df["Date"] = df["Crime_Date"]
    # normalize column names to match cleaned CSV naming where useful
    rename_map = {
        "Case_Number": "Case Number",
        "Crime_Date": "Date" if "Date" not in df.columns else "Crime_Date",
        "Primary_Type": "Primary Type",
        "Location_Description": "Location Description",
        "Community_Area": "Community Area",
    }
    # avoid overwriting Date if already aliased
    safe_rename = {}
    for k, v in rename_map.items():
        if k in df.columns and v not in df.columns:
            safe_rename[k] = v
    if safe_rename:
        df = df.rename(columns=safe_rename)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def test_connection() -> tuple[bool, str]:
    try:
        engine = get_sqlalchemy_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "MySQL connection successful."
    except Exception as e:
        return False, str(e)


def get_db_summary() -> dict:
    engine = get_sqlalchemy_engine()
    queries = {
        "total_records": "SELECT COUNT(*) AS v FROM crime_records",
        "unique_categories": "SELECT COUNT(DISTINCT Primary_Type) AS v FROM crime_records",
        "districts": "SELECT COUNT(DISTINCT District) AS v FROM crime_records",
        "min_date": "SELECT MIN(Crime_Date) AS v FROM crime_records",
        "max_date": "SELECT MAX(Crime_Date) AS v FROM crime_records",
    }
    out = {}
    with engine.connect() as conn:
        for k, q in queries.items():
            out[k] = conn.execute(text(q)).scalar()
    return out
