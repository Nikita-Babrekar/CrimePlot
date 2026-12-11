import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from utils.analysis import community_area_counts, district_counts
from utils.data_source import load_data_with_source, render_data_source_sidebar
from utils.geospatial import (
    build_hotspot_map,
    build_zone_map,
    compute_density_zones,
    geocode_place_osm,
    nearby_incidents,
    prepare_geo_dataframe,
    reverse_geocode_osm,
    zone_summary,
)

st.set_page_config(page_title="Geospatial Analysis - CrimePlot", page_icon="🗺️", layout="wide")
st.title("Geospatial Analysis")
st.write(
    "Explore historical incident locations, density hotspots, and area-level patterns. "
    "Maps use OpenStreetMap tiles (no API key). Place search uses OpenStreetMap Nominatim."
)


@st.cache_data(show_spinner=True, ttl=3600)
def cached_geocode(query: str):
    return geocode_place_osm(query, limit=5, countrycodes="us")


@st.cache_data(show_spinner=False, ttl=3600)
def cached_reverse(lat: float, lon: float):
    return reverse_geocode_osm(lat, lon)


source = render_data_source_sidebar(default="csv")
try:
    df, active_source = load_data_with_source(source)
except FileNotFoundError:
    st.error("Cleaned dataset not found at `data/cleaned_crime_data.csv`.")
    st.stop()
st.caption(f"Active data source: {'MySQL (crimeplot.crime_records)' if active_source == 'mysql' else 'CSV (data/cleaned_crime_data.csv)'}")

# Sidebar filters
st.sidebar.header("Map filters")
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

if "District" in filtered.columns:
    districts = sorted(filtered["District"].dropna().astype(str).unique().tolist())
    selected_d = st.sidebar.multiselect("District", options=districts, default=[])
    if selected_d:
        filtered = filtered[filtered["District"].astype(str).isin(selected_d)]

geo = prepare_geo_dataframe(filtered)
st.caption(f"Mapped records (valid coordinates): {len(geo):,} of {len(filtered):,} filtered records")

# OpenStreetMap place search (no API key)
st.subheader("OpenStreetMap place search (no API key)")
st.write("Search a place/address using OpenStreetMap Nominatim, then use it for nearby-incident analysis.")
search_col1, search_col2 = st.columns([3, 1])
query = search_col1.text_input("Place or address", value="Chicago, IL", help="Uses OpenStreetMap Nominatim (no API key).")
do_search = search_col2.button("Search OSM")

if "osm_results" not in st.session_state:
    st.session_state["osm_results"] = []
if "osm_selected" not in st.session_state:
    st.session_state["osm_selected"] = None

if do_search:
    try:
        st.session_state["osm_results"] = cached_geocode(query)
        st.session_state["osm_selected"] = st.session_state["osm_results"][0] if st.session_state["osm_results"] else None
    except Exception as e:
        st.session_state["osm_results"] = []
        st.session_state["osm_selected"] = None
        st.warning(f"OpenStreetMap search unavailable: {e}")

results = st.session_state.get("osm_results", [])
selected_place = st.session_state.get("osm_selected")
if results:
    labels = [r["display_name"] for r in results]
    idx = 0
    if selected_place and selected_place.get("display_name") in labels:
        idx = labels.index(selected_place["display_name"])
    chosen = st.selectbox("Search results", options=labels, index=idx)
    selected_place = next((r for r in results if r["display_name"] == chosen), results[0])
    st.session_state["osm_selected"] = selected_place
    st.info(f"Selected: {selected_place['display_name']} ({selected_place['lat']:.6f}, {selected_place['lon']:.6f})")
else:
    st.caption("Tip: enter a place like 'Millennium Park, Chicago' and click Search OSM.")

center = None
if selected_place:
    center = (float(selected_place["lat"]), float(selected_place["lon"]))

# Zone settings
st.sidebar.subheader("Density zone settings")
grid_precision = st.sidebar.select_slider("Grid precision (higher = smaller cells)", options=[2, 3, 4], value=3)
high_pct = st.sidebar.slider("High-density percentile (Red)", min_value=0.75, max_value=0.99, value=0.90, step=0.01)
med_pct = st.sidebar.slider("Moderate-density percentile (Orange)", min_value=0.50, max_value=0.95, value=0.70, step=0.01)
if med_pct > high_pct:
    st.sidebar.warning("Moderate percentile should be <= high percentile. Values will be normalized.")

max_points = st.sidebar.slider("Max points rendered on map", min_value=1000, max_value=10000, value=4000, step=500)

tab1, tab2, tab3 = st.tabs(["Hotspot Map", "Density Zones (Red/Orange/Green)", "Area Analysis"])

with tab1:
    st.subheader("Incident density heatmap")
    st.write("Heatmap shows historical concentration of incidents. Points are sampled for performance. Base map: OpenStreetMap (no API key).")
    with st.spinner("Building hotspot map..."):
        m = build_hotspot_map(filtered, max_points=max_points, center=center)
        if selected_place:
            import folium
            folium.Marker(
                location=center,
                tooltip="Selected OSM place",
                popup=folium.Popup(selected_place.get("display_name", "Selected place"), max_width=300),
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(m)
        st_folium(m, width=None, height=600, use_container_width=True)

with tab2:
    st.subheader("Historical incident-density zones")
    st.write(
        "Zones are based on transparent grid-cell incident counts (not predictions about individuals). "
        "Cells are classified using percentile thresholds of incident counts."
    )
    zoned_df, meta = compute_density_zones(filtered, grid_precision=grid_precision, high_percentile=high_pct, medium_percentile=med_pct)
    if zoned_df.empty:
        st.info("No valid coordinates available for the selected filters.")
    else:
        zsum = zone_summary(zoned_df)
        c1, c2, c3, c4 = st.columns(4)
        counts = {row["RiskZone"]: int(row["Incidents"]) for _, row in zsum.iterrows()}
        c1.metric("Red zone incidents", f"{counts.get('Red', 0):,}")
        c2.metric("Orange zone incidents", f"{counts.get('Orange', 0):,}")
        c3.metric("Green zone incidents", f"{counts.get('Green', 0):,}")
        c4.metric("Grid cells", f"{meta.get('cell_count', 0):,}")

        st.caption(
            f"Method: {meta.get('method')} | grid_precision={meta.get('grid_precision')} | "
            f"Red threshold >= {meta.get('high_threshold_incidents_per_cell'):.0f} incidents/cell | "
            f"Orange threshold >= {meta.get('medium_threshold_incidents_per_cell'):.0f} incidents/cell"
        )

        fig = px.bar(zsum, x="RiskZone", y="Incidents", color="RiskZone",
                     color_discrete_map={"Red": "#d73027", "Orange": "#fc8d59", "Green": "#1a9850"},
                     text="Incidents")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        with st.spinner("Building zone map..."):
            zm = build_zone_map(zoned_df, max_points=max_points)
            if selected_place:
                import folium
                folium.Marker(
                    location=center,
                    tooltip="Selected OSM place",
                    popup=folium.Popup(selected_place.get("display_name", "Selected place"), max_width=300),
                    icon=folium.Icon(color="blue", icon="info-sign"),
                ).add_to(zm)
            st_folium(zm, width=None, height=600, use_container_width=True)

with tab3:
    st.subheader("District and community area patterns")
    c1, c2 = st.columns(2)
    with c1:
        dist = district_counts(filtered)
        fig = px.bar(dist, x="District", y="Incidents", text="Incidents", title="Incidents by district")
        fig.update_layout(height=420, margin=dict(l=10, r=30, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        comm = community_area_counts(filtered, top_n=15)
        fig = px.bar(comm, x="Incidents", y="Community Area", orientation="h", text="Incidents", title="Top community areas")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420, margin=dict(l=10, r=30, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Nearby incident lookup (Haversine distance)")
    st.write("Find historical incidents within a radius of a point. Uses Haversine distance; coordinates can come from OSM search.")
    if geo.empty:
        st.info("No valid coordinates available.")
    else:
        default_lat = float(selected_place["lat"]) if selected_place else float(geo["Latitude"].mean())
        default_lon = float(selected_place["lon"]) if selected_place else float(geo["Longitude"].mean())
        a, b, c = st.columns(3)
        lat = a.number_input("Latitude", value=default_lat, format="%.6f")
        lon = b.number_input("Longitude", value=default_lon, format="%.6f")
        radius = c.slider("Radius (km)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)

        lookup_col1, lookup_col2 = st.columns([1, 2])
        do_reverse = lookup_col1.button("Reverse geocode point (OSM)")
        if do_reverse:
            try:
                place = cached_reverse(lat, lon)
                lookup_col2.success(f"OSM address: {place.get('display_name', 'N/A')}")
            except Exception as e:
                lookup_col2.warning(f"Reverse geocode unavailable: {e}")

        nearby = nearby_incidents(filtered, lat=lat, lon=lon, radius_km=radius, limit=300)
        st.write(f"Incidents found within {radius:.1f} km: **{len(nearby):,}**")
        if not nearby.empty:
            show_cols = [c for c in ["Date", "Primary Type", "Description", "Location Description", "District", "DistanceKM", "Latitude", "Longitude"] if c in nearby.columns]
            st.dataframe(nearby[show_cols].head(200), use_container_width=True, hide_index=True)
        else:
            st.info("No incidents found in the selected radius.")

st.caption("Base maps: © OpenStreetMap contributors (no API key). Geocoding: Nominatim/OSM (use responsibly).")
