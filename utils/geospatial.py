import math
import os
from typing import Optional

import numpy as np
import pandas as pd
import requests


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
OSM_USER_AGENT = os.getenv("OSM_USER_AGENT", "CrimePlot/1.0 (educational project; contact: local-user)")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Calculate great-circle distance between two points in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(float(lat1)), math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlambda = math.radians(float(lon2) - float(lon1))
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def prepare_geo_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with valid coordinates for mapping/spatial analysis."""
    data = df.copy()
    data.columns = data.columns.str.strip()

    for col in ["Latitude", "Longitude"]:
        if col not in data.columns:
            return data.iloc[0:0].copy()
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    for col in ["Primary Type", "Description", "Location Description", "District", "Community Area"]:
        if col in data.columns:
            data[col] = data[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    valid = (
        data["Latitude"].between(-90, 90)
        & data["Longitude"].between(-180, 180)
        & data["Latitude"].notna()
        & data["Longitude"].notna()
    )
    return data.loc[valid].copy()


def sample_points(df: pd.DataFrame, max_points: int = 5000, random_state: int = 42) -> pd.DataFrame:
    data = prepare_geo_dataframe(df)
    if len(data) <= max_points:
        return data
    return data.sample(n=max_points, random_state=random_state)


def compute_density_zones(
    df: pd.DataFrame,
    grid_precision: int = 3,
    high_percentile: float = 0.90,
    medium_percentile: float = 0.70,
) -> tuple[pd.DataFrame, dict]:
    """Assign Red/Orange/Green zones based on historical incident density.

    Density is computed by grouping incidents into grid cells (rounded lat/lon).
    Thresholds are transparent percentile cutoffs of non-zero cell counts.
    """
    data = prepare_geo_dataframe(df)
    if data.empty:
        return data, {"method": "grid_density", "grid_precision": grid_precision, "counts": {}}

    lat_col = f"lat_bin_{grid_precision}"
    lon_col = f"lon_bin_{grid_precision}"
    data[lat_col] = data["Latitude"].round(grid_precision)
    data[lon_col] = data["Longitude"].round(grid_precision)

    cell_counts = (
        data.groupby([lat_col, lon_col], as_index=False)
        .size()
        .rename(columns={"size": "IncidentCount"})
    )

    counts = cell_counts["IncidentCount"]
    high_threshold = float(counts.quantile(high_percentile))
    medium_threshold = float(counts.quantile(medium_percentile))

    # ensure sensible ordering
    if medium_threshold > high_threshold:
        medium_threshold, high_threshold = high_threshold, medium_threshold
    if high_threshold < 1:
        high_threshold = 1.0
    if medium_threshold < 1:
        medium_threshold = 1.0

    def _zone(n: int) -> str:
        if n >= high_threshold:
            return "Red"
        if n >= medium_threshold:
            return "Orange"
        return "Green"

    cell_counts["RiskZone"] = cell_counts["IncidentCount"].apply(_zone)
    out = data.merge(cell_counts, on=[lat_col, lon_col], how="left")

    meta = {
        "method": "grid_density_percentile",
        "grid_precision": grid_precision,
        "high_percentile": high_percentile,
        "medium_percentile": medium_percentile,
        "high_threshold_incidents_per_cell": high_threshold,
        "medium_threshold_incidents_per_cell": medium_threshold,
        "cell_count": int(len(cell_counts)),
        "zone_counts": out["RiskZone"].value_counts().to_dict(),
    }
    return out, meta


def zone_summary(df_with_zones: pd.DataFrame) -> pd.DataFrame:
    if "RiskZone" not in df_with_zones.columns:
        return pd.DataFrame(columns=["RiskZone", "Incidents"])
    order = ["Red", "Orange", "Green"]
    out = (
        df_with_zones["RiskZone"]
        .value_counts()
        .reindex(order, fill_value=0)
        .rename_axis("RiskZone")
        .reset_index(name="Incidents")
    )
    return out


def _add_base_tiles(m):
    """Add OpenStreetMap base tile layer (no API key required)."""
    import folium

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        control=True,
        attr="&copy; OpenStreetMap contributors",
    ).add_to(m)


def build_hotspot_map(
    df: pd.DataFrame,
    max_points: int = 4000,
    center: Optional[tuple[float, float]] = None,
    zoom_start: int = 11,
):
    """Create a Folium map with incidents and a heatmap layer."""
    import folium
    from folium.plugins import HeatMap, MarkerCluster

    data = prepare_geo_dataframe(df)
    if data.empty:
        m = folium.Map(location=center or (41.8781, -87.6298), zoom_start=zoom_start, tiles=None)
        _add_base_tiles(m)
        folium.LayerControl(collapsed=False).add_to(m)
        return m

    if center is None:
        center = (float(data["Latitude"].mean()), float(data["Longitude"].mean()))

    m = folium.Map(location=center, zoom_start=zoom_start, tiles=None)
    _add_base_tiles(m)

    # Heatmap (use a sample for performance)
    heat_source = sample_points(data, max_points=max_points)
    heat_data = heat_source[["Latitude", "Longitude"]].values.tolist()
    HeatMap(heat_data, radius=8, blur=10, min_opacity=0.3, name="Incident Density Heatmap").add_to(m)

    # Clustered markers (smaller sample to keep map responsive)
    marker_source = sample_points(data, max_points=min(1500, max_points))
    cluster = MarkerCluster(name="Incident Points").add_to(m)
    for _, row in marker_source.iterrows():
        date_val = row.get("Date")
        date_str = ""
        if pd.notna(date_val):
            try:
                date_str = pd.to_datetime(date_val).strftime("%Y-%m-%d %H:%M")
            except Exception:
                date_str = str(date_val)
        popup = (
            f"<b>{row.get('Primary Type', 'UNKNOWN')}</b><br>"
            f"{row.get('Description', '')}<br>"
            f"Location: {row.get('Location Description', 'UNKNOWN')}<br>"
            f"District: {row.get('District', 'UNKNOWN')}<br>"
            f"Date: {date_str}"
        )
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=3,
            color="#d62728",
            fill=True,
            fill_opacity=0.6,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(cluster)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def build_zone_map(df_with_zones: pd.DataFrame, max_points: int = 4000, zoom_start: int = 11):
    """Create a Folium map colored by historical density zone."""
    import folium

    data = prepare_geo_dataframe(df_with_zones)
    if data.empty:
        m = folium.Map(location=(41.8781, -87.6298), zoom_start=zoom_start, tiles=None)
        _add_base_tiles(m)
        folium.LayerControl(collapsed=False).add_to(m)
        return m

    if "RiskZone" not in data.columns:
        return build_hotspot_map(data, max_points=max_points, zoom_start=zoom_start)

    center = (float(data["Latitude"].mean()), float(data["Longitude"].mean()))
    m = folium.Map(location=center, zoom_start=zoom_start, tiles=None)
    _add_base_tiles(m)

    color_map = {"Red": "#d73027", "Orange": "#fc8d59", "Green": "#1a9850"}
    sample = sample_points(data, max_points=max_points)
    for zone, group in sample.groupby("RiskZone"):
        fg = folium.FeatureGroup(name=f"{zone} zone ({len(group)} shown)", show=(zone != "Green"))
        color = color_map.get(zone, "#666666")
        for _, row in group.iterrows():
            popup = (
                f"<b>{row.get('Primary Type', 'UNKNOWN')}</b><br>"
                f"Zone: {zone}<br>"
                f"Cell incidents: {row.get('IncidentCount', 'N/A')}<br>"
                f"District: {row.get('District', 'UNKNOWN')}"
            )
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=3,
                color=color,
                fill=True,
                fill_opacity=0.55,
                popup=folium.Popup(popup, max_width=280),
            ).add_to(fg)
        fg.add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000; background: white;
                padding: 10px 12px; border: 1px solid #bbb; border-radius: 4px; font-size: 13px;">
      <b>Historical incident density</b><br>
      <span style="color:#d73027;">&#9679;</span> Red: high density<br>
      <span style="color:#fc8d59;">&#9679;</span> Orange: moderate density<br>
      <span style="color:#1a9850;">&#9679;</span> Green: lower density<br>
      <span style="font-size:11px;color:#555;">Based on grid-cell incident counts (percentile thresholds).</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def nearby_incidents(df: pd.DataFrame, lat: float, lon: float, radius_km: float = 1.0, limit: int = 200) -> pd.DataFrame:
    """Return incidents within radius_km of a point, with distance."""
    data = prepare_geo_dataframe(df)
    if data.empty:
        return data
    # rough bounding box to reduce work (~1 deg lat ~ 111km)
    lat_delta = radius_km / 111.0
    lon_delta = radius_km / (111.0 * max(math.cos(math.radians(lat)), 0.2))
    candidates = data[
        data["Latitude"].between(lat - lat_delta, lat + lat_delta)
        & data["Longitude"].between(lon - lon_delta, lon + lon_delta)
    ].copy()
    if candidates.empty:
        return candidates

    candidates["DistanceKM"] = candidates.apply(
        lambda r: haversine_km(lat, lon, r["Latitude"], r["Longitude"]), axis=1
    )
    out = candidates[candidates["DistanceKM"] <= radius_km].sort_values("DistanceKM").head(limit)
    return out


def geocode_place_osm(query: str, limit: int = 5, countrycodes: str = "us") -> list[dict]:
    """Search a place using OpenStreetMap Nominatim (no API key).

    Notes: Nominatim requires a descriptive User-Agent and reasonable request rate.
    """
    query = (query or "").strip()
    if not query:
        return []
    params = {
        "q": query,
        "format": "jsonv2",
        "limit": limit,
        "addressdetails": 1,
    }
    if countrycodes:
        params["countrycodes"] = countrycodes
    headers = {"User-Agent": OSM_USER_AGENT}
    resp = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    results = resp.json() or []
    out = []
    for r in results:
        out.append(
            {
                "display_name": r.get("display_name"),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "type": r.get("type"),
                "importance": r.get("importance"),
            }
        )
    return out


def reverse_geocode_osm(lat: float, lon: float) -> dict:
    """Reverse geocode coordinates using OpenStreetMap Nominatim (no API key)."""
    params = {"lat": lat, "lon": lon, "format": "jsonv2"}
    headers = {"User-Agent": OSM_USER_AGENT}
    resp = requests.get(NOMINATIM_REVERSE_URL, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json() or {}
    return {
        "display_name": data.get("display_name"),
        "lat": float(data["lat"]) if data.get("lat") else lat,
        "lon": float(data["lon"]) if data.get("lon") else lon,
        "type": data.get("type"),
    }
