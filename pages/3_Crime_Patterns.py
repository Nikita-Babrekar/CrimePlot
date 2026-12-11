import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analysis import crime_category_counts, hourly_distribution, monthly_by_category, weekday_distribution
from utils.data_source import load_data_with_source, render_data_source_sidebar
from utils.similarity import find_similar_incidents, find_similar_pairs_near_location

st.set_page_config(page_title="Crime Patterns - CrimePlot", page_icon="🔎", layout="wide")
st.title("Crime Patterns")
st.write(
    "Explore recurring historical incident patterns using time trends and text similarity (TF-IDF + cosine similarity). "
    "Similarity results indicate similar historical descriptions and should be used for analyst review, not as proof of the same offender."
)

source = render_data_source_sidebar(default="csv")
try:
    df, active_source = load_data_with_source(source)
except FileNotFoundError:
    st.error("Cleaned dataset not found at `data/cleaned_crime_data.csv`.")
    st.stop()
st.caption(f"Active data source: {'MySQL (crimeplot.crime_records)' if active_source == 'mysql' else 'CSV (data/cleaned_crime_data.csv)'}")

# Filters
st.sidebar.header("Filters")
filtered = df.copy()
if "Date" in filtered.columns and filtered["Date"].notna().any():
    min_date = filtered["Date"].min().date()
    max_date = filtered["Date"].max().date()
    date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered = filtered[(filtered["Date"] >= start) & (filtered["Date"] <= end)]

if "Primary Type" in filtered.columns:
    categories = sorted(filtered["Primary Type"].dropna().astype(str).str.upper().unique().tolist())
    selected = st.sidebar.multiselect("Crime category", options=categories, default=[])
    if selected:
        filtered = filtered[filtered["Primary Type"].astype(str).str.upper().isin(selected)]

st.subheader("Time-based patterns")
c1, c2 = st.columns(2)
with c1:
    hourly = hourly_distribution(filtered)
    fig = px.line(hourly, x="Hour Label", y="Incidents", markers=True, title="Incidents by hour of day")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    weekday = weekday_distribution(filtered)
    fig = px.bar(weekday, x="Weekday", y="Incidents", text="Incidents", title="Incidents by weekday")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Monthly trend for top categories")
mcat = monthly_by_category(filtered, top_n=6)
if not mcat.empty:
    fig = px.area(mcat, x="Month", y="Incidents", color="Primary Type", title="Monthly trend by top crime categories")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Not enough data to display category trend.")

st.subheader("Top categories (selected filters)")
cat = crime_category_counts(filtered, top_n=10)
fig = px.bar(cat, x="Incidents", y="Primary Type", orientation="h", text="Incidents")
fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=380, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Historical incident description similarity (NLP)")
st.write(
    "Enter an incident description or keywords. The system uses TF-IDF vectorization and cosine similarity to find similar historical records. "
    "This supports pattern review; it does not identify suspects."
)

col1, col2 = st.columns([2, 1])
with col1:
    query_text = st.text_area(
        "Description / keywords",
        value="RETAIL THEFT DEPARTMENT STORE",
        height=100,
        help="Example: 'BATTERY DOMESTIC SIMPLE' or 'MOTOR VEHICLE THEFT AUTOMOBILE'",
    )
with col2:
    top_n = st.slider("Number of matches", min_value=5, max_value=30, value=10)
    min_sim = st.slider("Minimum similarity", min_value=0.0, max_value=1.0, value=0.10, step=0.05)
    max_rows = st.select_slider("Records to scan (performance)", options=[10000, 25000, 50000, 100000, len(filtered)], value=50000)

if st.button("Find similar historical incidents", type="primary"):
    if not query_text.strip():
        st.warning("Please enter a description or keywords.")
    else:
        with st.spinner("Computing TF-IDF similarity..."):
            matches = find_similar_incidents(
                filtered,
                query_text=query_text,
                top_n=top_n,
                max_rows=max_rows if max_rows <= len(filtered) else len(filtered),
                min_similarity=min_sim,
            )
        if matches.empty:
            st.info("No similar incidents found for the selected threshold/filters.")
        else:
            st.success(f"Found {len(matches)} similar historical incident(s).")
            st.dataframe(matches, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Geographical proximity + text similarity (pattern review)")
st.write(
    "Find pairs of nearby historical incidents with similar descriptions. "
    "This can highlight recurring local patterns for human review."
)

geo_df = filtered.copy()
for col in ["Latitude", "Longitude"]:
    if col in geo_df.columns:
        geo_df[col] = pd.to_numeric(geo_df[col], errors="coerce")
geo_df = geo_df.dropna(subset=["Latitude", "Longitude"]) if "Latitude" in geo_df.columns and "Longitude" in geo_df.columns else geo_df.iloc[0:0]

if geo_df.empty:
    st.info("No valid coordinates available for proximity analysis.")
else:
    default_lat = float(geo_df["Latitude"].mean())
    default_lon = float(geo_df["Longitude"].mean())
    a, b, c, d = st.columns(4)
    lat = a.number_input("Latitude", value=default_lat, format="%.6f", key="pat_lat")
    lon = b.number_input("Longitude", value=default_lon, format="%.6f", key="pat_lon")
    radius = c.slider("Radius (km)", min_value=0.1, max_value=3.0, value=0.5, step=0.1)
    pair_min_sim = d.slider("Min text similarity", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

    if st.button("Find nearby similar incident pairs"):
        with st.spinner("Scanning nearby incidents and comparing descriptions..."):
            pairs = find_similar_pairs_near_location(
                filtered,
                lat=lat,
                lon=lon,
                radius_km=radius,
                top_n=20,
                min_similarity=pair_min_sim,
                max_rows=800,
            )
        if pairs.empty:
            st.info("No similar nearby incident pairs found with the current settings.")
        else:
            st.success(f"Found {len(pairs)} similar nearby incident pair(s).")
            st.dataframe(pairs, use_container_width=True, hide_index=True)

st.caption("Method: TF-IDF (1-2 grams) + cosine similarity; proximity uses Haversine distance. Maps/geocoding use OpenStreetMap (no API key).")
