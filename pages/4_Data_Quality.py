import pandas as pd
import plotly.express as px
import streamlit as st

from utils.cleaning import clean_dataset

RAW_PATH = "data/crime_data.csv"
CLEANED_PATH = "data/cleaned_crime_data.csv"

st.set_page_config(page_title="Data Quality - CrimePlot", page_icon="🧹", layout="wide")
st.title("Data Quality")
st.write(
    "Review raw vs cleaned dataset quality, missing values, duplicates, coordinate validity, and cleaning outcomes."
)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def load_cleaned(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


raw_df = None
cleaned_df = None

col_load1, col_load2 = st.columns(2)
with col_load1:
    try:
        raw_df = load_csv(RAW_PATH)
        st.success(f"Loaded raw dataset: {RAW_PATH}")
    except FileNotFoundError:
        st.error(f"Raw dataset not found: {RAW_PATH}")

with col_load2:
    try:
        cleaned_df = load_cleaned(CLEANED_PATH)
        st.success(f"Loaded cleaned dataset: {CLEANED_PATH}")
    except FileNotFoundError:
        st.warning(f"Cleaned dataset not found: {CLEANED_PATH}")

if raw_df is None:
    st.stop()

# Compute report (from raw) for transparency
with st.spinner("Computing cleaning report from raw data..."):
    cleaned_preview, report = clean_dataset(raw_df)

# Use saved cleaned dataset if available, else preview
effective_cleaned = cleaned_df if cleaned_df is not None else cleaned_preview

st.subheader("Cleaning summary")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Original records", f"{report['Original Records']:,}")
c2.metric("Final records", f"{report['Final Records']:,}")
c3.metric("Records removed", f"{report['Records Removed']:,}")
c4.metric("Missing values remaining", f"{report['Missing Values Remaining']:,}")
c5.metric("Valid coordinates", f"{report['Valid Coordinates']:,}")

with st.expander("Raw cleaning report (details)"):
    st.json(report)

st.divider()
st.subheader("Raw vs cleaned comparison")
comp = pd.DataFrame(
    {
        "Metric": ["Rows", "Columns", "Missing values (total)", "Duplicate IDs"],
        "Raw": [
            len(raw_df),
            len(raw_df.columns),
            int(raw_df.isnull().sum().sum()),
            int(raw_df["ID"].duplicated().sum()) if "ID" in raw_df.columns else 0,
        ],
        "Cleaned": [
            len(effective_cleaned),
            len(effective_cleaned.columns),
            int(effective_cleaned.isnull().sum().sum()),
            int(effective_cleaned["ID"].duplicated().sum()) if "ID" in effective_cleaned.columns else 0,
        ],
    }
)
st.dataframe(comp, use_container_width=True, hide_index=True)

left, right = st.columns(2)
with left:
    st.subheader("Missing values by column (raw)")
    missing_raw = (
        raw_df.isnull().sum()
        .sort_values(ascending=False)
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )
    missing_raw = missing_raw[missing_raw["Missing Values"] > 0].head(15)
    if not missing_raw.empty:
        fig = px.bar(missing_raw, x="Missing Values", y="Column", orientation="h", text="Missing Values")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No missing values found in raw dataset.")

with right:
    st.subheader("Missing values by column (cleaned)")
    missing_clean = (
        effective_cleaned.isnull().sum()
        .sort_values(ascending=False)
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )
    missing_clean = missing_clean[missing_clean["Missing Values"] > 0].head(15)
    if not missing_clean.empty:
        fig = px.bar(missing_clean, x="Missing Values", y="Column", orientation="h", text="Missing Values")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values remaining in cleaned dataset (or only none detected).")

st.subheader("Coordinate validity (raw data)")
if "Latitude" in raw_df.columns and "Longitude" in raw_df.columns:
    lat = pd.to_numeric(raw_df["Latitude"], errors="coerce")
    lon = pd.to_numeric(raw_df["Longitude"], errors="coerce")
    valid = lat.between(-90, 90) & lon.between(-180, 180) & lat.notna() & lon.notna()
    missing_coords = lat.isna() | lon.isna()
    invalid_coords = (~valid) & (~missing_coords)
    coord_summary = pd.DataFrame({
        "Status": ["Valid coordinates", "Missing coordinates", "Invalid coordinates"],
        "Records": [int(valid.sum()), int(missing_coords.sum()), int(invalid_coords.sum())],
    })
    fig = px.pie(coord_summary, names="Status", values="Records", hole=0.45)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(coord_summary, use_container_width=True, hide_index=True)
else:
    st.info("Latitude/Longitude columns not found in raw dataset.")

st.subheader("Data previews")
tab1, tab2 = st.tabs(["Raw (first 100 rows)", "Cleaned (first 100 rows)"])
with tab1:
    st.dataframe(raw_df.head(100), use_container_width=True, hide_index=True)
with tab2:
    st.dataframe(effective_cleaned.head(100), use_container_width=True, hide_index=True)

st.caption("Cleaning is performed by `utils/cleaning.py` (duplicate ID removal, date parsing, coordinate validation, text standardisation).")
