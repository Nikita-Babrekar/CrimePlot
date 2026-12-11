# CrimePlot

CrimePlot is a data analytics and geospatial intelligence dashboard for exploring historical crime incidents (Chicago Crimes 2025 dataset). It combines data cleaning, SQL-ready storage, geospatial hotspot analysis, and NLP-based pattern similarity.

## Features
- Data cleaning pipeline (duplicates, date parsing, coordinate validation, text standardisation)
- Crime overview analytics (category, monthly/district/time trends, arrest/domestic distributions)
- Geospatial analysis with **OpenStreetMap maps (no API key)**
- Historical incident-density zones (Red/Orange/Green) using transparent grid-cell percentile thresholds
- Nearby incident lookup using Haversine distance
- OpenStreetMap place search / reverse geocoding (Nominatim, no API key)
- NLP similarity for historical incident descriptions (TF-IDF + cosine similarity)
- Data quality dashboard (raw vs cleaned)
- Optional MySQL storage/load path (env-configured)

## Project structure
- `app.py` - main Streamlit dashboard
- `pages/` - Streamlit pages (Overview, Geospatial, Patterns, Data Quality)
- `utils/cleaning.py` - cleaning + data quality report
- `utils/analysis.py` - aggregations/KPIs
- `utils/geospatial.py` - maps, OSM geocoding, density zones, Haversine
- `utils/similarity.py` - TF-IDF/cosine similarity
- `database/db_connection.py` - MySQL connection/helpers (env-configured)
- `database/load_to_mysql.py` - CSV -> MySQL loader CLI
- `data/` - raw/cleaned CSV files

## Setup (Windows / PowerShell)
```powershell
cd D:\CrimePlot
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the dashboard
```powershell
cd D:\CrimePlot
.\venv\Scripts\python.exe -m streamlit run app.py
```

The app defaults to the cleaned CSV (`data/cleaned_crime_data.csv`).

## OpenStreetMap (no API key)
- Map tiles are loaded from OpenStreetMap (`https://www.openstreetmap.org`) via Folium.
- Place search and reverse geocoding use OSM Nominatim endpoints (no API key).
- Nominatim has usage policies/rate limits; use responsibly and set a descriptive user agent if deploying:
  - `OSM_USER_AGENT="CrimePlot/1.0 (contact: you@example.com)"`

## Optional: MySQL integration
The dashboard can read from MySQL (`crimeplot.crime_records`) when configured.

### 1) Configure environment variables (PowerShell)
```powershell
$env:CRIMEPLOT_DB_HOST="localhost"
$env:CRIMEPLOT_DB_PORT="3306"
$env:CRIMEPLOT_DB_USER="root"
$env:CRIMEPLOT_DB_PASSWORD="your_password"
$env:CRIMEPLOT_DB_NAME="crimeplot"
```

### 2) Create DB/table and load cleaned CSV
```powershell
cd D:\CrimePlot
.\venv\Scripts\python.exe database\load_to_mysql.py init-db
.\venv\Scripts\python.exe database\load_to_mysql.py load-csv --csv data\cleaned_crime_data.csv
.\venv\Scripts\python.exe database\load_to_mysql.py summary
```

### 3) Use in dashboard
In the app sidebar, switch **Data source** to **MySQL (crimeplot.crime_records)**.
If MySQL is unavailable, the app falls back to CSV.

## Data cleaning pipeline (rebuild cleaned CSV)
```powershell
cd D:\CrimePlot
.\venv\Scripts\python.exe test_cleaning.py
```

## Notes
- Coordinates in the source dataset are approximate/block-level (privacy-shifted).
- Density zones and similarity results are for historical pattern analysis and human review, not prediction or offender identification.
