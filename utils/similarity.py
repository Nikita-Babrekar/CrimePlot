from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.geospatial import haversine_km, prepare_geo_dataframe


def prepare_text_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare dataframe for text similarity analysis."""
    data = df.copy()
    data.columns = data.columns.str.strip()

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for col in ["Latitude", "Longitude"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in ["Primary Type", "Description", "Location Description", "District", "Community Area", "Case Number"]:
        if col in data.columns:
            data[col] = data[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    # Build a text field for similarity. Include category + description for better signal.
    type_part = data["Primary Type"] if "Primary Type" in data.columns else ""
    desc_part = data["Description"] if "Description" in data.columns else ""
    loc_part = data["Location Description"] if "Location Description" in data.columns else ""
    data["SimilarityText"] = (
        type_part.astype(str) + " " + desc_part.astype(str) + " " + loc_part.astype(str)
    ).str.strip()

    # Keep rows that have some meaningful text
    data = data[data["SimilarityText"].str.len() > 0].copy()
    data = data.reset_index(drop=True)
    return data


def build_tfidf_model(
    df: pd.DataFrame,
    max_features: int = 5000,
    min_df: int = 2,
    max_rows: Optional[int] = None,
    random_state: int = 42,
):
    """Fit a TF-IDF model on incident similarity text.

    Returns (vectorizer, tfidf_matrix, prepared_dataframe).
    If max_rows is set, a deterministic sample is used for performance.
    """
    data = prepare_text_dataframe(df)
    if max_rows is not None and len(data) > max_rows:
        data = data.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(data["SimilarityText"].fillna(""))
    return vectorizer, matrix, data


def find_similar_incidents(
    df: pd.DataFrame,
    query_text: str,
    top_n: int = 10,
    max_rows: int = 50000,
    min_similarity: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """Find historical incidents with descriptions similar to query_text.

    Uses TF-IDF + cosine similarity. Returns top_n matches with similarity score.
    """
    if not query_text or not str(query_text).strip():
        return pd.DataFrame()

    vectorizer, matrix, data = build_tfidf_model(
        df, max_rows=max_rows, random_state=random_state
    )
    query_vec = vectorizer.transform([str(query_text)])
    sims = cosine_similarity(query_vec, matrix).flatten()

    data = data.copy()
    data["SimilarityScore"] = sims
    out = data[data["SimilarityScore"] >= min_similarity].sort_values(
        "SimilarityScore", ascending=False
    ).head(top_n)

    return _format_similarity_output(out)


def find_similar_to_record(
    df: pd.DataFrame,
    record_index: int,
    top_n: int = 10,
    max_rows: int = 50000,
    min_similarity: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """Find incidents similar to a specific record (by positional index in prepared data)."""
    vectorizer, matrix, data = build_tfidf_model(
        df, max_rows=max_rows, random_state=random_state
    )
    if record_index < 0 or record_index >= matrix.shape[0]:
        return pd.DataFrame()

    sims = cosine_similarity(matrix[record_index], matrix).flatten()
    data = data.copy()
    data["SimilarityScore"] = sims
    # exclude the record itself
    data = data.drop(index=record_index)
    out = data[data["SimilarityScore"] >= min_similarity].sort_values(
        "SimilarityScore", ascending=False
    ).head(top_n)
    return _format_similarity_output(out)


def find_similar_pairs_near_location(
    df: pd.DataFrame,
    lat: float,
    lon: float,
    radius_km: float = 1.0,
    top_n: int = 15,
    min_similarity: float = 0.2,
    max_rows: int = 1000,
) -> pd.DataFrame:
    """Find similar historical incident pairs within a geographic radius.

    This is intended for analyst review of recurring patterns. It compares
    incident descriptions (TF-IDF cosine similarity) among incidents that are
    geographically close to the selected point.
    """
    geo = prepare_geo_dataframe(df)
    if geo.empty:
        return pd.DataFrame()

    lat_delta = radius_km / 111.0
    lon_delta = radius_km / (111.0 * max(np.cos(np.radians(lat)), 0.2))
    candidates = geo[
        geo["Latitude"].between(lat - lat_delta, lat + lat_delta)
        & geo["Longitude"].between(lon - lon_delta, lon + lon_delta)
    ].copy()
    if candidates.empty:
        return pd.DataFrame()

    candidates["DistanceFromPointKM"] = candidates.apply(
        lambda r: haversine_km(lat, lon, r["Latitude"], r["Longitude"]), axis=1
    )
    candidates = candidates[candidates["DistanceFromPointKM"] <= radius_km].copy()
    candidates = candidates.head(max_rows).reset_index(drop=True)
    if len(candidates) < 2:
        return pd.DataFrame()

    candidates = prepare_text_dataframe(candidates)
    if len(candidates) < 2:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", max_features=3000, min_df=1, ngram_range=(1, 2)
    )
    matrix = vectorizer.fit_transform(candidates["SimilarityText"].fillna(""))
    sim_matrix = cosine_similarity(matrix)

    rows = []
    n = sim_matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score < min_similarity:
                continue
            a = candidates.iloc[i]
            b = candidates.iloc[j]
            try:
                dist_ab = haversine_km(a["Latitude"], a["Longitude"], b["Latitude"], b["Longitude"])
            except Exception:
                dist_ab = np.nan
            rows.append(
                {
                    "Incident A ID": a.get("ID", ""),
                    "Incident A Type": a.get("Primary Type", ""),
                    "Incident A Description": a.get("Description", ""),
                    "Incident A Date": a.get("Date", ""),
                    "Incident B ID": b.get("ID", ""),
                    "Incident B Type": b.get("Primary Type", ""),
                    "Incident B Description": b.get("Description", ""),
                    "Incident B Date": b.get("Date", ""),
                    "Text Similarity": round(score, 4),
                    "Distance Between Incidents (km)": round(dist_ab, 4) if pd.notna(dist_ab) else np.nan,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["Text Similarity", "Distance Between Incidents (km)"], ascending=[False, True]).head(top_n)
    return out.reset_index(drop=True)


def similarity_summary(df: pd.DataFrame, query_text: str, max_rows: int = 50000) -> dict:
    """Return a small summary for a similarity query."""
    matches = find_similar_incidents(df, query_text=query_text, top_n=10, max_rows=max_rows, min_similarity=0.05)
    return {
        "query": query_text,
        "matches_found": int(len(matches)),
        "top_similarity": float(matches["SimilarityScore"].max()) if not matches.empty else 0.0,
    }


def _format_similarity_output(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    cols = [
        "ID",
        "Case Number",
        "Date",
        "Primary Type",
        "Description",
        "Location Description",
        "District",
        "Community Area",
        "Arrest",
        "Domestic",
        "Latitude",
        "Longitude",
        "SimilarityScore",
    ]
    existing = [c for c in cols if c in df.columns]
    out = df[existing].copy()
    if "SimilarityScore" in out.columns:
        out["SimilarityScore"] = out["SimilarityScore"].round(4)
    return out.reset_index(drop=True)
