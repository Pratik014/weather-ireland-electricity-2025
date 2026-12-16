-- Team 6: PostgreSQL layout
-- raw       : data exactly as loaded from the source files
-- clean     : one cleaned table per dataset
-- analytics : the joined tables used for analysis and charts
--
-- The tables themselves are created by the pipeline (python -m team6.run_pipeline):
--
--   raw.eirgrid_system_data         Simon      EirGrid Excel as delivered (35,040 rows, 15-min, local time)
--   raw.met_dublin_airport          Dhanashri  Met Éireann CSV as text, all rows since 1946 (+ hour_utc)
--   clean.weather_sites             Pratik     Open-Meteo weather, 1 row per site per hour (26,280)  PK (site, time_utc)
--   clean.eirgrid_hourly            Simon      EirGrid hourly, UTC (8,760)                            PK (hour_utc)
--   clean.dublin_weather_hourly     Dhanashri  Dublin Airport 2025 hourly (8,760)                     PK (hour_utc)
--   clean.dublin_weather_daily      Dhanashri  Dublin Airport 2025 daily (365)                        PK (date)
--   analytics.hourly_energy_weather Simon      the 3 clean tables joined on hour_utc (8,760)         PK (hour_utc)
--   analytics.daily_energy_weather  Simon      daily summary of the joined table (365)               PK (date_utc)
--
-- MongoDB (database team6, collection raw_weather) holds Pratik's raw Open-Meteo JSON.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS clean;
CREATE SCHEMA IF NOT EXISTS analytics;
