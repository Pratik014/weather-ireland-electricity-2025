"""Step 1 - Ingestion: load each raw dataset and store it, unchanged, in a database.

Pratik    : Open-Meteo weather API (JSON)       -> MongoDB    team6.raw_weather
Simon     : EirGrid system data (Excel)         -> PostgreSQL raw.eirgrid_system_data
Dhanashri : Met Éireann Dublin Airport (CSV)    -> PostgreSQL raw.met_dublin_airport
"""

import io
import json
import re
import time
from datetime import datetime, timezone

import pandas as pd
import requests
from sqlalchemy import text

from team6 import storage
from team6.utils.paths import eirgrid_file, met_file, sample_data_direct, weather_files


# ================================================================ Pratik: Open-Meteo weather
SITES = {"cork": (51.915638, -8.406586),
         "galway": (53.321613, -9.068451),
         "donegal": (54.65729, -8.16568)}
WEATHER_VARIABLES = "wind_speed_100m,shortwave_radiation,direct_radiation,diffuse_radiation,cloud_cover"
API_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_weather(site):
    """Download one site's 2025 hourly weather (GMT = UTC); fall back to data/raw/ if the API is down."""
    lat, lon = SITES[site]
    params = {"latitude": lat, "longitude": lon, "start_date": "2025-01-01", "end_date": "2025-12-31",
              "hourly": WEATHER_VARIABLES, "timezone": "GMT"}
    try:
        response = requests.get(API_URL, params=params, timeout=60)
        response.raise_for_status()
        print(f"  {site}: downloaded from the Open-Meteo API")
        return response.json()
    except Exception as error:
        print(f"  {site}: API not reachable ({type(error).__name__}), using data/raw file")
        with open(weather_files[site], encoding="utf-8") as file:
            return json.load(file)


def ingest_weather():
    """Store one raw JSON document per site in MongoDB (as delivered + site name + load time)."""
    collection = storage.get_mongo_db()["raw_weather"]
    collection.delete_many({})  # safe to re-run
    for site in SITES:
        doc = fetch_weather(site)
        collection.insert_one({**doc, "site": site, "loaded_at": datetime.now(timezone.utc)})
    return collection.count_documents({})


def read_weather_raw():
    """Query the raw weather documents back from MongoDB."""
    collection = storage.get_mongo_db()["raw_weather"]
    return list(collection.find({}, {"_id": 0, "site": 1, "latitude": 1, "longitude": 1, "hourly": 1}))


# ================================================================ Simon: EirGrid system data
def snake_case(column_name):
    """'IE Wind Generation' -> 'ie_wind_generation', 'EWIC I/C' -> 'ewic_ic'."""
    col = str(column_name).strip().lower()
    col = col.replace("i/c", "ic")
    col = re.sub(r"[^a-z0-9]+", "_", col)
    return col.strip("_")


def ingest_eirgrid():
    """EirGrid Excel -> raw.eirgrid_system_data (data columns only; the last 3 are notes text)."""
    raw_data = pd.read_excel(eirgrid_file)
    df = raw_data.iloc[:, :38].copy()  # keep just data, not notes
    df.columns = [snake_case(c) for c in df.columns]
    return storage.save_table(df, "raw", "eirgrid_system_data")


# ================================================================ Dhanashri: Met Éireann Dublin Airport
MET_COLUMN_MAPPING = {"ind": "ind_rain", "ind.1": "ind_temp", "ind.2": "ind_wetb",
                      "ind.3": "ind_wdsp", "ind.4": "ind_wddir"}


def find_met_header(data_path=met_file):
    """The CSV starts with station notes; return the index of the real header line ('date,...')."""
    with open(data_path, encoding="utf-8-sig") as file:
        return next(i for i, line in enumerate(file) if line.strip().lower().startswith("date,"))


def ingest_met(data_path=met_file, chunksize=100_000):
    """Load the full Met Éireann history (since 1946) into raw.met_dublin_airport.

    Read in chunks and loaded with PostgreSQL COPY, so the 709k rows never sit in memory at
    once. Values stay as text, exactly as in the file, plus an hour_utc timestamp for filtering.
    """
    start_time = time.perf_counter()
    engine = storage.get_engine()
    header_row = find_met_header(data_path)
    columns = (pd.read_csv(data_path, skiprows=header_row, nrows=0)
               .rename(columns=MET_COLUMN_MAPPING).columns.tolist())
    column_definitions = ",".join(f'"{col}" TEXT' for col in columns)

    total_rows = 0
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS raw.met_dublin_airport"))  # safe to re-run
        conn.execute(text(f"CREATE TABLE raw.met_dublin_airport ({column_definitions}, "
                          "hour_utc TIMESTAMP NOT NULL)"))
        cursor = conn.connection.cursor()
        try:
            for chunk in pd.read_csv(data_path, skiprows=header_row, chunksize=chunksize,
                                     dtype=str, keep_default_na=False):
                chunk = chunk.rename(columns=MET_COLUMN_MAPPING)
                chunk["hour_utc"] = pd.to_datetime(chunk["date"].str.strip(), format="%d-%b-%Y %H:%M",
                                                   errors="raise")
                buffer = io.StringIO()
                chunk.to_csv(buffer, index=False, header=False)
                buffer.seek(0)
                cursor.copy_expert("COPY raw.met_dublin_airport FROM STDIN WITH (FORMAT CSV)", buffer)
                total_rows += len(chunk)
        finally:
            cursor.close()
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_met_hour_utc ON raw.met_dublin_airport (hour_utc)"))

    print(f"  loaded {total_rows:,} rows in {time.perf_counter() - start_time:.1f} s")
    return total_rows


# ================================================================ shared: samples for the submission
def make_samples():
    """Small extracts of each raw file for the submission ZIP (data/sample/)."""
    missing = [p.name for p in [*weather_files.values(), eirgrid_file, met_file] if not p.exists()]
    if missing:
        print(f"  skipped: raw files not in data/raw/ ({', '.join(missing)})")
        return
    for site, path in weather_files.items():
        with open(path, encoding="utf-8") as file:
            doc = json.load(file)
        doc["hourly"] = {k: v[:48] for k, v in doc["hourly"].items()}  # first 2 days
        with open(sample_data_direct / f"{site}_weather_sample.json", "w", encoding="utf-8") as file:
            json.dump(doc, file, indent=1)
    pd.read_excel(eirgrid_file, nrows=192).iloc[:, :38].to_csv(
        sample_data_direct / "eirgrid_sample.csv", index=False)  # first 2 days (15-min)
    header_row = find_met_header()
    pd.read_csv(met_file, skiprows=header_row, nrows=500, dtype=str, keep_default_na=False).to_csv(
        sample_data_direct / "met_dublin_airport_sample.csv", index=False)
