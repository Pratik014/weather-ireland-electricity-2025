"""Step 2 - Preprocessing: query each raw dataset back, clean it, store it again, then join.

Pratik    : clean_weather    MongoDB raw_weather              -> clean.weather_sites
Simon     : clean_eirgrid    raw.eirgrid_system_data          -> clean.eirgrid_hourly
Dhanashri : clean_met        raw.met_dublin_airport (2025)    -> clean.dublin_weather_hourly / _daily
Simon     : integrate        the 3 clean tables, on hour_utc  -> analytics.hourly_energy_weather / _daily
"""

import time

import numpy as np
import pandas as pd

from team6 import ingestion, storage

SITES = ["cork", "galway", "donegal"]
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


# ================================================================ Pratik: Open-Meteo weather
def clean_weather(docs):
    """Raw Open-Meteo documents -> one row per site per hour.

    - the nested 'hourly' lists become rows (semi-structured -> table)
    - time is read as UTC (the API was asked for GMT)
    - wind speed also in m/s (unit used in wind-energy papers)
    - duplicate site-hours and missing rows are removed (there are none in 2025)
    """
    frames = []
    for doc in docs:
        site_df = pd.DataFrame(doc["hourly"])
        site_df["site"] = doc["site"]
        site_df["latitude"] = doc["latitude"]
        site_df["longitude"] = doc["longitude"]
        frames.append(site_df)

    weather = pd.concat(frames, ignore_index=True)
    weather["time_utc"] = pd.to_datetime(weather.pop("time"), utc=True)
    weather["wind_speed_100m_ms"] = (weather["wind_speed_100m"] / 3.6).round(2)
    weather = weather.drop_duplicates(["site", "time_utc"]).dropna()
    weather = weather[["time_utc", "site", "latitude", "longitude", "wind_speed_100m", "wind_speed_100m_ms",
                       "shortwave_radiation", "direct_radiation", "diffuse_radiation", "cloud_cover"]]
    weather = weather.sort_values(["site", "time_utc"]).reset_index(drop=True)

    assert len(weather) == 3 * 8760, f"Expected 26,280 rows, got {len(weather)}"
    return weather


def prepare_weather():
    """MongoDB raw -> clean.weather_sites (+ CSV). Returns the number of rows stored."""
    weather = clean_weather(ingestion.read_weather_raw())
    rows = storage.save_table(weather, "clean", "weather_sites", primary_key=["site", "time_utc"])
    storage.save_cleaned_csv(weather, "weather_sites_clean")
    return rows


# ================================================================ Simon: EirGrid system data
def clean_eirgrid(df):
    """EirGrid raw 15-minute data -> hourly UTC table.

    - local time -> UTC: timestamp_utc = datetime - gmt_offset (fixes the clock-change hours)
    - checks: no duplicate and no missing 15-minute timestamps
    - 15 min -> hourly: mean of the 4 readings (they are average MW values)
    - fraction columns (penetration, SNSP, oversupply %) -> percent
    - new column: ie_wind_unused_mw = wind availability - wind generation
    """
    df = df.copy()
    df["datetime_local"] = pd.to_datetime(df["datetime"])
    df["timestamp_utc"] = df["datetime_local"] - pd.to_timedelta(df["gmt_offset"], unit="h")

    duplicates = df["timestamp_utc"].duplicated().sum()
    expected = pd.date_range("2025-01-01 00:00:00", "2025-12-31 23:45:00", freq="15min")
    missing = len(set(expected) - set(df["timestamp_utc"]))
    assert duplicates == 0 and missing == 0, "Time conversion failed"

    df["hour_utc"] = df["timestamp_utc"].dt.floor("h")
    numeric = df.select_dtypes(include="number").columns.drop("gmt_offset", errors="ignore")
    df_hourly = df.groupby("hour_utc", as_index=False)[numeric].mean()
    assert len(df_hourly) == 8760, f"Expected 8760 rows, got {len(df_hourly)}"

    fraction_cols = [c for c in df_hourly if "penetration" in c or "snsp" in c or "oversupply_percentage" in c]
    for col in fraction_cols:
        df_hourly[col] = df_hourly[col] * 100

    df_hourly["ie_wind_unused_mw"] = df_hourly["ie_wind_availability"] - df_hourly["ie_wind_generation"]
    return df_hourly


def prepare_eirgrid():
    """raw.eirgrid_system_data -> clean.eirgrid_hourly (+ CSV). Returns the number of rows stored."""
    df = storage.read_sql("SELECT * FROM raw.eirgrid_system_data")
    df_hourly = clean_eirgrid(df)
    rows = storage.save_table(df_hourly, "clean", "eirgrid_hourly", primary_key="hour_utc")
    storage.save_cleaned_csv(df_hourly, "eirgrid_hourly_clean")
    return rows


# ================================================================ Dhanashri: Met Éireann Dublin Airport
def clean_met(df):
    """Met Éireann raw text rows (2025) -> numeric hourly table + daily summary.

    - text values -> numbers (blanks become missing)
    - wind speed knots -> km/h (x 1.852) so it matches Open-Meteo
    - checks: 8,760 unique hours, 365 days
    """
    df = df.drop(columns=["date"])
    numeric_columns = df.columns.drop("hour_utc")
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
    df["hour_utc"] = pd.to_datetime(df["hour_utc"])
    df["wind_speed_kmh"] = df["wdsp"] * 1.852  # knots -> km/h

    assert len(df) == 8760
    assert df["hour_utc"].is_unique

    daily = df.resample("D", on="hour_utc").agg(
        temp_mean=("temp", "mean"),
        temp_min=("temp", "min"),
        temp_max=("temp", "max"),
        rainfall_mm=("rain", "sum"),
        sunshine_hours=("sun", "sum"),
        humidity_mean=("rhum", "mean"),
        wind_speed_kmh=("wind_speed_kmh", "mean"),
        pressure_mean=("msl", "mean"),
    ).reset_index().rename(columns={"hour_utc": "date"})
    assert len(daily) == 365
    return df, daily


def prepare_met():
    """2025 selected with SQL inside PostgreSQL -> clean.dublin_weather_hourly / _daily (+ CSVs)."""
    start_time = time.perf_counter()
    raw = storage.read_sql("""
        SELECT *
        FROM raw.met_dublin_airport
        WHERE hour_utc >= '2025-01-01' AND hour_utc < '2026-01-01'
        ORDER BY hour_utc
    """)
    hourly, daily = clean_met(raw)
    print(f"  missing temperature values: {hourly['temp'].isna().sum()}")
    rows_h = storage.save_table(hourly, "clean", "dublin_weather_hourly", primary_key="hour_utc")
    rows_d = storage.save_table(daily, "clean", "dublin_weather_daily", primary_key="date")
    storage.save_cleaned_csv(hourly, "dublin_weather_hourly_clean")
    storage.save_cleaned_csv(daily, "dublin_weather_daily_clean")
    print(f"  ({time.perf_counter() - start_time:.1f} s)")
    return rows_h, rows_d


# ================================================================ Simon: integration (the join)
WEATHER_VARIABLES = ["wind_speed_100m", "wind_speed_100m_ms", "shortwave_radiation",
                     "direct_radiation", "diffuse_radiation", "cloud_cover"]

DAILY_AGGREGATION = {
    "season": "first", "month": "first", "is_weekend": "first",
    "ie_demand": "mean", "ie_generation": "mean", "ie_wind_generation": "mean",
    "ie_wind_availability": "mean", "ie_wind_unused_mw": "mean", "ie_solar_generation": "mean",
    "ie_wind_penetration": "mean", "ie_wind_capacity_factor": "mean",
    "wind_speed_100m_mean": "mean", "wind_speed_100m_cork": "mean", "wind_speed_100m_galway": "mean",
    "wind_speed_100m_donegal": "mean", "shortwave_radiation_mean": "mean", "cloud_cover_mean": "mean",
    "dublin_temp": "mean", "snsp": "mean",
    "is_high_snsp": "sum", "ai_oversupply": "sum", "is_oversupply": "sum", "dublin_rain": "sum",
}


def integrate(df_grid, df_sites, df_dublin):
    """Join grid + 3 weather sites + Dublin weather on hour_utc; add features; build the daily table.

    Returns (df_hourly, df_daily): 8,760 and 365 rows.
    """
    # make all hour keys the same: naive UTC, floored to the hour
    df_grid = df_grid.copy()
    df_sites = df_sites.copy()
    df_dublin = df_dublin.copy()
    df_grid["hour_utc"] = pd.to_datetime(df_grid["hour_utc"], utc=True).dt.tz_localize(None).dt.floor("h")
    df_sites["hour_utc"] = pd.to_datetime(df_sites["time_utc"], utc=True).dt.tz_localize(None).dt.floor("h")
    df_dublin["hour_utc"] = pd.to_datetime(df_dublin["hour_utc"], utc=True).dt.tz_localize(None).dt.floor("h")

    # one column per site and variable, e.g. wind_speed_100m_galway
    df_sites_wide = df_sites.pivot(index="hour_utc", columns="site", values=WEATHER_VARIABLES)
    df_sites_wide.columns = [f"{var}_{site}" for var, site in df_sites_wide.columns]
    df_sites_wide = df_sites_wide.reset_index()
    for var in ["wind_speed_100m", "shortwave_radiation", "cloud_cover"]:
        site_columns = [f"{var}_{s}" for s in SITES if f"{var}_{s}" in df_sites_wide.columns]
        if site_columns:
            df_sites_wide[f"{var}_mean"] = df_sites_wide[site_columns].mean(axis=1)

    # Dublin columns get a dublin_ prefix
    dublin_columns = [c for c in df_dublin.columns if c != "hour_utc"]
    df_dublin_prefix = df_dublin[["hour_utc"] + dublin_columns].rename(
        columns={c: f"dublin_{c}" for c in dublin_columns})

    df_hourly = (df_grid
                 .merge(df_sites_wide, on="hour_utc", how="inner")
                 .merge(df_dublin_prefix, on="hour_utc", how="inner")
                 .sort_values("hour_utc")
                 .reset_index(drop=True))

    # new variables
    df_hourly["hour_of_day"] = df_hourly["hour_utc"].dt.hour
    df_hourly["day_of_week"] = df_hourly["hour_utc"].dt.dayofweek
    df_hourly["is_weekend"] = df_hourly["day_of_week"].isin([5, 6])
    df_hourly["month"] = df_hourly["hour_utc"].dt.month
    df_hourly["season"] = df_hourly["month"].map(SEASON_MAP)

    peak_wind = df_hourly["ie_wind_generation"].max()
    df_hourly["ie_wind_capacity_factor"] = (df_hourly["ie_wind_generation"] / peak_wind) * 100.0
    df_hourly["ie_wind_dispatch_ratio"] = np.where(
        df_hourly["ie_wind_availability"] > 0,
        df_hourly["ie_wind_generation"] / df_hourly["ie_wind_availability"],
        np.nan)
    df_hourly["is_high_snsp"] = df_hourly["snsp"] >= 70
    df_hourly["is_oversupply"] = df_hourly["ai_oversupply"] > 0.0

    assert len(df_hourly) == 8760, f"Expected 8760 joined hours, got {len(df_hourly)}"

    # daily table: one row per day
    valid_columns = {k: v for k, v in DAILY_AGGREGATION.items() if k in df_hourly.columns}
    df_hourly["date_utc"] = df_hourly["hour_utc"].dt.date
    df_daily = df_hourly.groupby("date_utc", as_index=False).agg(valid_columns)
    return df_hourly, df_daily


def build_analytics():
    """Read the 3 clean tables from PostgreSQL, join them and store the analytics tables."""
    df_grid = storage.read_sql("SELECT * FROM clean.eirgrid_hourly ORDER BY hour_utc")
    df_sites = storage.read_sql("SELECT * FROM clean.weather_sites")
    df_dublin = storage.read_sql("SELECT * FROM clean.dublin_weather_hourly")
    df_hourly, df_daily = integrate(df_grid, df_sites, df_dublin)
    rows_h = storage.save_table(df_hourly, "analytics", "hourly_energy_weather", primary_key="hour_utc")
    rows_d = storage.save_table(df_daily, "analytics", "daily_energy_weather", primary_key="date_utc")
    return rows_h, rows_d, df_hourly.shape[1]


def load_analytics():
    """Read the joined hourly and daily tables back from PostgreSQL."""
    hourly = storage.read_sql("SELECT * FROM analytics.hourly_energy_weather ORDER BY hour_utc")
    daily = storage.read_sql("SELECT * FROM analytics.daily_energy_weather ORDER BY date_utc")
    hourly["hour_utc"] = pd.to_datetime(hourly["hour_utc"])
    return hourly, daily
