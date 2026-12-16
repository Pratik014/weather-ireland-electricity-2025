# Team 6: How weather drives Ireland's electricity system (2025)

Analytics Programming and Data Visualisation group project by **Pratik, Simon and Dhanashri**.

The whole project runs with **one command**:

```bash
python -m team6.run_pipeline
```

It loads three raw datasets into databases, cleans them, joins them by the hour, runs the
analysis and makes every chart (about 30 seconds on a laptop).

## Datasets (one per team member)

| Owner | Dataset | Format | Records | Raw store |
|---|---|---|---|---|
| Pratik | Open-Meteo historical weather API: Cork, Galway, Donegal | JSON (semi-structured) | 26,280 | MongoDB `team6.raw_weather` |
| Simon | EirGrid System Data Qtr-Hourly 2025 | Excel | 35,040 | PostgreSQL `raw.eirgrid_system_data` |
| Dhanashri | Met Éireann hourly data, Dublin Airport (hly532) | CSV | 709,297 | PostgreSQL `raw.met_dublin_airport` |

## Pipeline

```
Open-Meteo API (JSON) ──► MongoDB raw_weather ──────────► clean.weather_sites ──────┐
EirGrid Excel ──────────► PostgreSQL raw.eirgrid ───────► clean.eirgrid_hourly ─────┼─► analytics.hourly_energy_weather (8,760)
Met Éireann CSV ────────► PostgreSQL raw.met_dublin ────► clean.dublin_weather_* ───┘   analytics.daily_energy_weather  (365)
                                                                                             │
                                                     analysis.py ─► results/outputs/   visualisation.py ─► results/figures/
```

## Project structure

```
Team6_Code/
├── README.md
├── requirements.txt
├── app.py                       Streamlit dashboard
├── .env.example                 database settings (copy to .env)
├── data/
│   ├── raw/                     the 5 original files (not changed by the code)
│   ├── cleaned/                 CSV copies of the clean tables (made by the pipeline)
│   └── sample/                  small extracts of each raw file (made by the pipeline)
├── notebooks/                   development notebooks, one per member and step (01-06)
├── sql/
│   └── create_tables.sql        schemas raw / clean / analytics + table list
├── team6/
│   ├── __init__.py
│   ├── run_pipeline.py          runs every step in order
│   ├── ingestion.py             step 1: raw data -> MongoDB / PostgreSQL
│   ├── preprocessing.py         step 2-3: cleaning + the hourly / daily join
│   ├── storage.py               database connections and save helpers
│   ├── analysis.py              step 4: statistics, t-test, wind models
│   ├── visualisation.py         step 5: seaborn PNG + plotly HTML charts
│   └── utils/
│       ├── __init__.py
│       └── paths.py             all folder and file paths
└── results/
    ├── figures/                 charts (PNG + interactive HTML)
    └── outputs/                 result tables (CSV)
```

## Who wrote what

Each module has one section per member, marked `# ==== <Name>: ...`.

| Module | Pratik | Simon | Dhanashri |
|---|---|---|---|
| ingestion.py | `fetch_weather`, `ingest_weather`, `read_weather_raw` | `snake_case`, `ingest_eirgrid` | `find_met_header`, `ingest_met` |
| preprocessing.py | `clean_weather`, `prepare_weather` | `clean_eirgrid`, `prepare_eirgrid`, `integrate`, `build_analytics` | `clean_met`, `prepare_met` |
| analysis.py | `prepare_solar_data`, `solar_by_hour_month`, `solar_by_cloud`, `monthly_wind_solar`, `solar_summary` | `wind_correlations`, `wind_models`, `monthly_unused_wind` | `load_demand_data`, `temperature_demand_analysis`, `cold_mild_analysis`, `prepare_chart_data` |
| visualisation.py | 7 charts `pratik_1` … `pratik_7` (incl. map + animations) | 5 charts (correlations, availability vs generation, unused wind, models, feature importance) | 5 plotly charts (temperature, cold vs mild, seasonal demand, wind penetration, unused wind) |
| notebooks | 01, 05 | 02, 04, 06 | 03 |

## Setup (once)

1. **Python 3.11+**, then in a terminal inside `Team6_Code`:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. **Databases.** PostgreSQL and MongoDB, either installed locally or with Docker:
   ```bash
   docker run -d --name team6_postgres -p 5432:5432 -e POSTGRES_USER=team6 -e POSTGRES_PASSWORD=team6 -e POSTGRES_DB=team6 postgres:16
   docker run -d --name team6_mongo -p 27017:27017 mongo:7
   ```
3. **Settings.** Copy `.env.example` to `.env` and set `PG_URL` (and `MONGO_URI` if MongoDB is not
   on `localhost:27017`).
4. **Data.** Put the 5 original files in `data/raw/` (names in `team6/utils/paths.py`).

## Run

```bash
python -m team6.run_pipeline                   # everything
python -m team6.run_pipeline --from clean      # raw data already loaded
python -m team6.run_pipeline --from join       # clean tables already built
python -m team6.run_pipeline --from analysis   # only analysis + charts
```

**In Google Colab**, from a notebook cell (the secrets are passed to the script as environment
variables):
```python
import os
from google.colab import userdata
os.environ["PG_URL"] = userdata.get("PG_URL")
os.environ["MONGO_URI"] = userdata.get("MONGO_URI")   # e.g. a MongoDB Atlas link
!cd /content/drive/MyDrive/Team6_Code && pip install -q -r requirements.txt && python -m team6.run_pipeline
```

## Dashboard (Streamlit)

`app.py` is an interactive dashboard with one tab per member, plus the data table.
It reads `data/cleaned/analytics_hourly_energy_weather.csv`, which the pipeline saves, so the
online version needs no database password.

```bash
streamlit run app.py            # on your laptop: opens http://localhost:8501
```

Public link: the repository is deployed on Streamlit Community Cloud (share.streamlit.io),
main file `app.py`.

## Results (all from the pipeline)

| Question | Result |
|---|---|
| Sunlight vs solar generation (Pratik) | r = 0.89; summer solar peaks at 13:00 (487 MW); clear middays 465 MW vs 261 MW under heavy cloud |
| Wind vs solar (Pratik) | hourly r = −0.19, monthly r = −0.86: wind peaks in winter, solar in summer |
| Wind model, tested on Nov–Dec (Simon) | linear regression R² = 0.865, MAE 280 MW; random forest R² = 0.878, MAE 261 MW; Galway most important (72%) |
| Temperature vs demand (Dhanashri) | weekday r = −0.737 (n = 261); cold weekdays +608 MW vs mild (Welch t = 15.3, p < 0.001) |

## Notes

- All times are UTC. EirGrid uses Irish local time, so `clean_eirgrid` subtracts the GMT offset;
  Pratik's solar charts convert back to Irish time because the sun follows the local clock.
- If the Open-Meteo API can't be reached, `fetch_weather` uses the saved JSON in `data/raw/`.
- The random forest uses `random_state=42`, so its results are the same on every run.
- Every step replaces its own tables, so the pipeline can be run again safely.
- `.env` and `data/raw/` are in `.gitignore`: no passwords or large files go to GitHub.
