import pandas as pd
import streamlit as st

from database.mysql_source import get_db_summary, load_table_df, mysql_configured, test_connection

DATA_PATH = "data/cleaned_crime_data.csv"


@st.cache_data(show_spinner=False)
def load_csv_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def render_data_source_sidebar(default: str = "csv"):
    """Sidebar control for choosing CSV vs MySQL and showing status."""
    st.sidebar.header("Data source")
    options = ["CSV (cleaned file)", "MySQL (crimeplot.crime_records)"]
    default_idx = 0 if default == "csv" else 1
    choice = st.sidebar.radio("Load data from", options=options, index=default_idx)

    source = "csv" if choice.startswith("CSV") else "mysql"

    if source == "mysql":
        ok, msg = test_connection()
        if ok:
            st.sidebar.success("MySQL connected")
            try:
                summary = get_db_summary()
                st.sidebar.caption(f"DB records: {summary.get('total_records', 'N/A')}")
            except Exception:
                # connection may work but table may not exist yet
                st.sidebar.caption("Connected (table summary unavailable)")
        else:
            st.sidebar.error("MySQL not available")
            st.sidebar.caption(msg)
            st.sidebar.info("Falling back to CSV. Set env vars and load data with database/load_to_mysql.py.")
            source = "csv"

    return source


def load_data_with_source(source: str) -> tuple[pd.DataFrame, str]:
    """Load from selected source, falling back to CSV if MySQL fails."""
    if source == "mysql":
        try:
            df = load_table_df("crime_records")
            # Ensure Date column exists
            if "Date" not in df.columns and "Crime_Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Crime_Date"], errors="coerce")
            return df, "mysql"
        except Exception as e:
            st.warning(f"MySQL load failed, using CSV instead. Details: {e}")
            return load_csv_data(), "csv"

    return load_csv_data(), "csv"
