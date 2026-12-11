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


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    data = df.copy()

    if "Date" in data.columns and data["Date"].notna().any():
        min_date = data["Date"].min().date()
        max_date = data["Date"].max().date()
        date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            data = data[(data["Date"] >= start) & (data["Date"] <= end)]

    if "Primary Type" in data.columns:
        categories = sorted(data["Primary Type"].dropna().astype(str).str.upper().unique().tolist())
        selected = st.sidebar.multiselect("Crime category", options=categories, default=[])
        if selected:
            data = data[data["Primary Type"].astype(str).str.upper().isin(selected)]

    if "District" in data.columns:
        districts = sorted(data["District"].dropna().astype(str).unique().tolist())
        selected_d = st.sidebar.multiselect("District", options=districts, default=[])
        if selected_d:
            data = data[data["District"].astype(str).isin(selected_d)]

    return data


def render_kpis(df: pd.DataFrame):
    kpis = get_kpis(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total incidents", f"{kpis['total_incidents']:,}")
    c2.metric("Arrest rate", f"{kpis['arrest_rate_pct']}%")
    c3.metric("Domestic incidents", f"{kpis['domestic_rate_pct']}%")
    c4.metric("Crime categories", f"{kpis['unique_categories']}")
    c5.metric("Districts", f"{kpis['unique_districts']}")

    if kpis["date_min"] is not None and kpis["date_max"] is not None:
        st.caption(f"Date range: {pd.to_datetime(kpis['date_min']).date()} to {pd.to_datetime(kpis['date_max']).date()}")


def main():
    st.set_page_config(page_title="CrimePlot", page_icon="🗺️", layout="wide")
    st.title("CrimePlot – Crime Analytics & Intelligence Platform")
    st.write(
        "Data-driven analysis of historical crime incidents for pattern discovery, hotspot identification, and operational planning. "
        "This dashboard uses historical records and presents aggregated insights (not predictions about individuals)."
    )

    source = render_data_source_sidebar(default="csv")
    try:
        df, active_source = load_data_with_source(source)
    except FileNotFoundError:
        st.error("Cleaned dataset not found at `data/cleaned_crime_data.csv`. Run the cleaning pipeline first.")
        st.stop()

    st.caption(f"Active data source: {'MySQL (crimeplot.crime_records)' if active_source == 'mysql' else 'CSV (data/cleaned_crime_data.csv)'}")

    filtered = apply_sidebar_filters(df)
    render_kpis(filtered)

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
        st.subheader("Top incident locations")
        loc = location_type_counts(filtered, top_n=10)
        fig = px.bar(loc, x="Incidents", y="Location Description", orientation="h", text="Incidents")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Incidents by hour of day")
        hourly = hourly_distribution(filtered)
        fig = px.bar(hourly, x="Hour Label", y="Incidents")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("Incidents by weekday")
        weekday = weekday_distribution(filtered)
        fig = px.bar(weekday, x="Weekday", y="Incidents", text="Incidents")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.subheader("Arrest outcome (historical records)")
        arrest = arrest_distribution(filtered)
        fig = px.pie(arrest, names="Arrest Status", values="Incidents", hole=0.45)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        st.subheader("Domestic-related incidents")
        domestic = domestic_distribution(filtered)
        fig = px.pie(domestic, names="Incident Type", values="Incidents", hole=0.45)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly trend by top crime categories")
    mcat = monthly_by_category(filtered, top_n=5)
    if not mcat.empty:
        fig = px.line(mcat, x="Month", y="Incidents", color="Primary Type", markers=True)
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data to display category trend.")

    st.subheader("Daily incident volume")
    daily = daily_trend(filtered)
    fig = px.line(daily, x="Day", y="Incidents")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.caption("Data source: Chicago Crimes 2025 (cleaned). Coordinates are approximate/block-level per source dataset. Maps use OpenStreetMap (no API key).")


if __name__ == "__main__":
    main()
