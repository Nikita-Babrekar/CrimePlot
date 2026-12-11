import pandas as pd


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized types used across analyses."""
    data = df.copy()
    data.columns = data.columns.str.strip()

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    for col in ["Latitude", "Longitude"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in ["Primary Type", "Description", "Location Description", "District", "Community Area"]:
        if col in data.columns:
            data[col] = data[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    for col in ["Arrest", "Domestic"]:
        if col in data.columns:
            data[col] = data[col].fillna(False).astype(bool)

    return data


def get_kpis(df: pd.DataFrame) -> dict:
    data = prepare_dataframe(df)
    total = len(data)
    arrest_count = int(data["Arrest"].sum()) if "Arrest" in data.columns else 0
    domestic_count = int(data["Domestic"].sum()) if "Domestic" in data.columns else 0
    unique_categories = int(data["Primary Type"].nunique()) if "Primary Type" in data.columns else 0
    unique_districts = int(data["District"].replace("UNKNOWN", pd.NA).dropna().nunique()) if "District" in data.columns else 0
    date_min = data["Date"].min() if "Date" in data.columns else None
    date_max = data["Date"].max() if "Date" in data.columns else None

    return {
        "total_incidents": total,
        "arrest_count": arrest_count,
        "arrest_rate_pct": round((arrest_count / total * 100), 2) if total else 0.0,
        "domestic_count": domestic_count,
        "domestic_rate_pct": round((domestic_count / total * 100), 2) if total else 0.0,
        "unique_categories": unique_categories,
        "unique_districts": unique_districts,
        "date_min": date_min,
        "date_max": date_max,
    }


def crime_category_counts(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Primary Type" not in data.columns:
        return pd.DataFrame(columns=["Primary Type", "Incidents"])
    out = (
        data["Primary Type"]
        .value_counts()
        .head(top_n)
        .rename_axis("Primary Type")
        .reset_index(name="Incidents")
    )
    return out


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns:
        return pd.DataFrame(columns=["Month", "Incidents"])
    tmp = data.dropna(subset=["Date"]).copy()
    tmp["Month"] = tmp["Date"].dt.to_period("M").dt.to_timestamp()
    out = (
        tmp.groupby("Month", as_index=False)
        .size()
        .rename(columns={"size": "Incidents"})
        .sort_values("Month")
    )
    return out


def daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns:
        return pd.DataFrame(columns=["Day", "Incidents"])
    tmp = data.dropna(subset=["Date"]).copy()
    tmp["Day"] = tmp["Date"].dt.date
    out = (
        tmp.groupby("Day", as_index=False)
        .size()
        .rename(columns={"size": "Incidents"})
        .sort_values("Day")
    )
    out["Day"] = pd.to_datetime(out["Day"])
    return out


def district_counts(df: pd.DataFrame, top_n: int = None) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "District" not in data.columns:
        return pd.DataFrame(columns=["District", "Incidents"])
    series = data["District"].replace({"UNKNOWN": pd.NA, "NAN": pd.NA}).dropna()
    # normalize numeric-like districts (e.g. 9.0 -> 9)
    def _norm(v):
        try:
            fv = float(v)
            if fv.is_integer():
                return str(int(fv))
        except Exception:
            pass
        return str(v).strip()

    series = series.map(_norm)
    counts = series.value_counts()
    if top_n:
        counts = counts.head(top_n)
    out = counts.rename_axis("District").reset_index(name="Incidents")
    # sort by numeric district when possible
    def _sort_key(v):
        try:
            return (0, int(v))
        except Exception:
            return (1, v)
    out = out.sort_values("District", key=lambda s: s.map(_sort_key)).reset_index(drop=True)
    return out


def location_type_counts(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    data = prepare_dataframe(df)
    col = "Location Description"
    if col not in data.columns:
        return pd.DataFrame(columns=["Location Description", "Incidents"])
    out = (
        data[col]
        .replace({"UNKNOWN": pd.NA, "NAN": pd.NA})
        .dropna()
        .value_counts()
        .head(top_n)
        .rename_axis("Location Description")
        .reset_index(name="Incidents")
    )
    return out


def arrest_distribution(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Arrest" not in data.columns:
        return pd.DataFrame(columns=["Arrest", "Incidents"])
    out = (
        data["Arrest"]
        .map({True: "Arrest Made", False: "No Arrest"})
        .value_counts()
        .rename_axis("Arrest Status")
        .reset_index(name="Incidents")
    )
    return out


def domestic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Domestic" not in data.columns:
        return pd.DataFrame(columns=["Domestic", "Incidents"])
    out = (
        data["Domestic"]
        .map({True: "Domestic", False: "Non-Domestic"})
        .value_counts()
        .rename_axis("Incident Type")
        .reset_index(name="Incidents")
    )
    return out


def hourly_distribution(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns:
        return pd.DataFrame(columns=["Hour", "Incidents"])
    tmp = data.dropna(subset=["Date"]).copy()
    tmp["Hour"] = tmp["Date"].dt.hour
    out = (
        tmp.groupby("Hour", as_index=False)
        .size()
        .rename(columns={"size": "Incidents"})
        .sort_values("Hour")
    )
    # ensure all hours present
    all_hours = pd.DataFrame({"Hour": range(24)})
    out = all_hours.merge(out, on="Hour", how="left").fillna({"Incidents": 0})
    out["Incidents"] = out["Incidents"].astype(int)
    out["Hour Label"] = out["Hour"].apply(lambda h: f"{int(h):02d}:00")
    return out


def weekday_distribution(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns:
        return pd.DataFrame(columns=["Weekday", "Incidents"])
    tmp = data.dropna(subset=["Date"]).copy()
    tmp["Weekday"] = tmp["Date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    out = (
        tmp.groupby("Weekday", as_index=False)
        .size()
        .rename(columns={"size": "Incidents"})
    )
    out["Weekday"] = pd.Categorical(out["Weekday"], categories=order, ordered=True)
    out = out.sort_values("Weekday")
    return out


def monthly_by_category(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns or "Primary Type" not in data.columns:
        return pd.DataFrame(columns=["Month", "Primary Type", "Incidents"])
    top_categories = data["Primary Type"].value_counts().head(top_n).index
    tmp = data[data["Primary Type"].isin(top_categories)].dropna(subset=["Date"]).copy()
    tmp["Month"] = tmp["Date"].dt.to_period("M").dt.to_timestamp()
    out = (
        tmp.groupby(["Month", "Primary Type"], as_index=False)
        .size()
        .rename(columns={"size": "Incidents"})
        .sort_values(["Month", "Incidents"], ascending=[True, False])
    )
    return out


def community_area_counts(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    data = prepare_dataframe(df)
    col = "Community Area"
    if col not in data.columns:
        return pd.DataFrame(columns=["Community Area", "Incidents"])
    series = data[col].replace({"UNKNOWN": pd.NA, "NAN": pd.NA}).dropna()

    def _norm(v):
        try:
            fv = float(v)
            if fv.is_integer():
                return str(int(fv))
        except Exception:
            pass
        return str(v).strip()

    series = series.map(_norm)
    out = (
        series.value_counts()
        .head(top_n)
        .rename_axis("Community Area")
        .reset_index(name="Incidents")
    )
    return out


def filter_by_date(df: pd.DataFrame, start_date=None, end_date=None) -> pd.DataFrame:
    data = prepare_dataframe(df)
    if "Date" not in data.columns:
        return data
    if start_date is not None:
        data = data[data["Date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        data = data[data["Date"] <= pd.to_datetime(end_date)]
    return data
