import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analysis import (
    arrest_distribution,
    crime_category_counts,
    daily_trend,
    district_counts,
    domestic_distribution,
    get_kpis,
    hourly_distribution,
    location_type_counts,
    monthly_by_category,
    monthly_trend,
    weekday_distribution,
)
from utils.data_source import load_data_with_source, render_data_source_sidebar

st.set_page_config(page_title="Crime Overview - CrimePlot", page_icon="📊", layout="wide")
st.title("Crime Overview")
st.write("Summary of historical crime incidents, categories, trends, and key distributions.")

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

kpis = get_kpis(filtered)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total incidents", f"{kpis['total_incidents']:,}")
c2.metric("Arrest rate", f"{kpis['arrest_rate_pct']}%")
c3.metric("Domestic rate", f"{kpis['domestic_rate_pct']}%")
c4.metric("Categories", f"{kpis['unique_categories']}")
c5.metric("Districts", f"{kpis['unique_districts']}")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Top crime categories")
    cat = crime_category_counts(filtered, top_n=12)
    fig = px.bar(cat, x="Incidents", y="Primary Type", orientation="h", text="Incidents")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Monthly incident trend")
    monthly = monthly_trend(filtered)
    fig = px.line(monthly, x="Month", y="Incidents", markers=True)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("District-wise incidents")
    dist = district_counts(filtered)
    fig = px.bar(dist, x="District", y="Incidents", text="Incidents")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.subheader("Top incident location types")
    loc = location_type_counts(filtered, top_n=10)
    fig = px.bar(loc, x="Incidents", y="Location Description", orientation="h", text="Incidents")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

c3, c4, c5 = st.columns(3)
with c3:
    st.subheader("By hour")
    hourly = hourly_distribution(filtered)
    fig = px.bar(hourly, x="Hour Label", y="Incidents")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
with c4:
    st.subheader("By weekday")
    weekday = weekday_distribution(filtered)
    fig = px.bar(weekday, x="Weekday", y="Incidents")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
with c5:
    st.subheader("Arrest outcome")
    arrest = arrest_distribution(filtered)
    fig = px.pie(arrest, names="Arrest Status", values="Incidents", hole=0.45)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Monthly trend by top crime categories")
mcat = monthly_by_category(filtered, top_n=5)
if not mcat.empty:
    fig = px.line(mcat, x="Month", y="Incidents", color="Primary Type", markers=True)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Daily incident volume")
daily = daily_trend(filtered)
fig = px.line(daily, x="Day", y="Incidents")
fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

st.caption("Source: Chicago Crimes 2025 (cleaned historical records). Maps use OpenStreetMap (no API key).")
