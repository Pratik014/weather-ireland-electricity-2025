"""Run the whole Team 6 project, from raw files to charts, with one command.

    python -m team6.run_pipeline                    every step
    python -m team6.run_pipeline --from clean       start at cleaning (raw data already loaded)
    python -m team6.run_pipeline --from join        start at the join
    python -m team6.run_pipeline --from analysis    only analysis + charts (tables already built)

Steps
    0  create the PostgreSQL schemas (raw, clean, analytics)
    1  ingestion      raw data -> MongoDB / PostgreSQL, unchanged
    2  preprocessing  clean each dataset -> clean.* tables (+ CSVs in data/cleaned/)
    3  integration    join the 3 clean tables on hour_utc -> analytics.* tables
    4  analysis       statistics, t-test, wind models -> results/outputs/
    5  visualisation  seaborn PNG + plotly HTML -> results/figures/
    6  samples        small extracts of each raw file -> data/sample/
"""

import argparse
import time

from team6 import analysis, ingestion, preprocessing, storage, visualisation

STEPS = ["ingest", "clean", "join", "analysis"]


def header(title):
    print(f"\n=== {title} ===")
    return time.perf_counter()


def main(start_from="ingest"):
    begin = time.perf_counter()
    start = STEPS.index(start_from)

    header("0. PostgreSQL schemas")
    storage.create_schemas()
    print("  raw, clean, analytics: ready")

    if start <= 0:
        t = header("1. Ingestion (raw data, stored unchanged)")
        print(f"  [Pratik]    MongoDB team6.raw_weather: {ingestion.ingest_weather()} documents")
        print(f"  [Simon]     raw.eirgrid_system_data: {ingestion.ingest_eirgrid():,} rows")
        print(f"  [Dhanashri] raw.met_dublin_airport: {ingestion.ingest_met():,} rows")
        print(f"  ({time.perf_counter() - t:.0f} s)")

    if start <= 1:
        t = header("2. Preprocessing (clean tables)")
        print(f"  [Pratik]    clean.weather_sites: {preprocessing.prepare_weather():,} rows")
        print(f"  [Simon]     clean.eirgrid_hourly: {preprocessing.prepare_eirgrid():,} rows")
        hourly_rows, daily_rows = preprocessing.prepare_met()
        print(f"  [Dhanashri] clean.dublin_weather_hourly: {hourly_rows:,} rows, "
              f"clean.dublin_weather_daily: {daily_rows:,} rows")
        print(f"  ({time.perf_counter() - t:.0f} s)")

    if start <= 2:
        header("3. Integration (Simon's join on hour_utc)")
        rows_h, rows_d, n_cols = preprocessing.build_analytics()
        print(f"  analytics.hourly_energy_weather: {rows_h:,} rows, {n_cols} columns")
        print(f"  analytics.daily_energy_weather: {rows_d:,} rows")

    header("4. Analysis")
    hourly, _daily = preprocessing.load_analytics()
    storage.save_cleaned_csv(hourly, "analytics_hourly_energy_weather")  # used by the dashboard (app.py)
    solar = analysis.run_solar_analysis(hourly)
    print("  [Pratik]")
    for _, row in solar["summary"].iterrows():
        print(f"    {row['measure']}: {row['value']}")
    wind = analysis.run_wind_analysis(hourly)
    print("  [Simon]")
    for _, row in wind["metrics"].iterrows():
        print(f"    {row['model']}: R² = {row['r2']:.3f}, MAE = {row['mae_mw']:.1f} MW")
    print("  [Dhanashri]")
    demand = analysis.run_demand_analysis(hourly)
    print("  tables saved in results/outputs/")

    header("5. Visualisation")
    files = visualisation.make_all(hourly, solar, wind, demand)
    print(f"  {len(files)} chart files in results/figures/")

    header("6. Samples for the submission")
    ingestion.make_samples()
    print("  saved in data/sample/")

    print(f"\nFinished in {time.perf_counter() - begin:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Team 6 pipeline")
    parser.add_argument("--from", dest="start_from", choices=STEPS, default="ingest",
                        help="step to start from (default: ingest = everything)")
    main(parser.parse_args().start_from)
