"""All project folders and file names in one place.

Every module imports its paths from here, so no path is typed twice.
"""

from pathlib import Path

project_root = Path(__file__).resolve().parents[2]  # Team6_Code/

data_direct = project_root / "data"
raw_data_direct = data_direct / "raw"          # original source files (never changed)
cleaned_data_direct = data_direct / "cleaned"  # CSV copies of the clean tables
sample_data_direct = data_direct / "sample"    # small extracts for the submission ZIP
sql_direct = project_root / "sql"
results_direct = project_root / "results"
figures_direct = results_direct / "figures"    # charts (PNG + interactive HTML)
outputs_direct = results_direct / "outputs"    # result tables (CSV)

# Source files in data/raw/
weather_files = {
    "cork": raw_data_direct / "cork_weather_2025.json",
    "galway": raw_data_direct / "galway_weather_2025.json",
    "donegal": raw_data_direct / "donegal_weather_2025.json",
}
eirgrid_file = raw_data_direct / "System-Data-Qtr-Hourly-2025-v13.xlsx"
met_file = raw_data_direct / "hly532.csv"

for folder in (cleaned_data_direct, sample_data_direct, figures_direct, outputs_direct):
    folder.mkdir(parents=True, exist_ok=True)
