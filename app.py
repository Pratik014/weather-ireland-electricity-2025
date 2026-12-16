"""Team 6 dashboard: how weather drives Ireland's electricity system in 2025.

Run on your laptop:   streamlit run app.py
Online:               Streamlit Community Cloud (see README, "Dashboard")

The app reads the joined hourly table (analytics.hourly_energy_weather). It uses the CSV copy in
data/cleaned/ that the pipeline saves, so the public app never needs the database password.
If that CSV is missing, it reads the table from PostgreSQL (PG_URL in .env or Streamlit secrets).
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from team6 import analysis, visualisation as viz
from team6.utils.paths import cleaned_data_direct

HOURLY_CSV = cleaned_data_direct / "analytics_hourly_energy_weather.csv"

st.set_page_config(page_title="Team 6 · Weather and Ireland's electricity", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------- data and analysis (cached)
@st.cache_data(show_spinner="Loading the joined hourly table...")
def load_hourly():
    if HOURLY_CSV.exists():
        return pd.read_csv(HOURLY_CSV, parse_dates=["hour_utc"]), "CSV snapshot of analytics.hourly_energy_weather"
    try:  # Streamlit Cloud secrets -> environment, so storage.get_pg_url() finds it
        if "PG_URL" in st.secrets:
            os.environ["PG_URL"] = st.secrets["PG_URL"]
    except Exception:
        pass
    from team6 import preprocessing
    hourly, _daily = preprocessing.load_analytics()
    return hourly, "PostgreSQL table analytics.hourly_energy_weather"


@st.cache_data(show_spinner="Running the analysis...")
def run_analysis(hourly):
    return (analysis.run_solar_analysis(hourly), analysis.run_wind_analysis(hourly),
            analysis.run_demand_analysis(hourly))


@st.cache_resource(show_spinner="Drawing the charts...")
def make_figures(_hourly, _solar, _wind, _demand):
    viz.set_pratik_style()
    s = _solar["solar"]
    figs = {
        "p1": viz.solar_vs_sunlight(s)[1],
        "p2": viz.solar_heatmap(_solar["solar_table"])[1],
        "p3": viz.solar_by_cloud_chart(_solar["cloud"]),
        "p4": viz.monthly_wind_solar_chart(_solar["monthly"])[1],
        "p5": viz.site_map(s),
        "p6": viz.solar_day_animation(s),
        "p7": viz.daily_sun_explorer(s),
    }
    viz.set_simon_style()
    figs.update({
        "s1": viz.wind_correlation_heatmap(_wind["correlations"]),
        "s2": viz.wind_generation_vs_availability(_hourly),
        "s3": viz.unused_wind_chart_monthly(_hourly, _wind["monthly_unused"]),
        "s4": viz.model_actual_vs_predicted(_wind["test_df"], _wind["metrics"]),
        "s5": viz.rf_feature_importance(_wind["importance"]),
    })
    c = _demand["chart_data"]
    figs.update({
        "d1": viz.temperature_demand_chart(c["temperature_demand"]),
        "d2": viz.cold_mild_chart(c["cold_mild"]),
        "d3": viz.seasonal_demand_chart(c["seasonal_demand"]),
        "d4": viz.wind_penetration_chart(c["wind_penetration"]),
        "d5": viz.unused_wind_chart(c["unused_wind"]),
    })
    plt.close("all")
    return figs


hourly, source = load_hourly()
solar, wind, demand = run_analysis(hourly)
figs = make_figures(hourly, solar, wind, demand)

summary = dict(zip(solar["summary"]["measure"], solar["summary"]["value"]))
metrics = wind["metrics"].set_index("model")
stats = demand["stats"]


def plot(key):
    fig = figs[key]
    if isinstance(fig, plt.Figure):
        st.pyplot(fig)
    else:
        st.plotly_chart(fig, theme=None)  # keep the team's own chart styles


def measure(text):
    """Value from Pratik's summary table whose name starts with the given text."""
    value = next(v for k, v in summary.items() if k.startswith(text))
    return f"{value:g}" if isinstance(value, float) else value


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Team 6")
    st.write("Pratik · Simon · Dhanashri")
    st.caption(f"Data: {source}\n\n{len(hourly):,} hours, {hourly.shape[1]} columns, "
               f"{hourly['hour_utc'].min():%d %b %Y} – {hourly['hour_utc'].max():%d %b %Y} (UTC)")
    st.download_button("Download the hourly data (CSV)", hourly.to_csv(index=False).encode(),
                       "hourly_energy_weather_2025.csv", "text/csv")

# ---------------------------------------------------------------- header
st.title("How does weather drive Ireland's electricity system in 2025?")
st.write("Three datasets joined hour by hour: Open-Meteo weather for **Cork, Galway and Donegal** "
         "(JSON API → MongoDB), **EirGrid** system data (Excel → PostgreSQL) and **Met Éireann** "
         "Dublin Airport observations (CSV → PostgreSQL). Ireland only.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Sunlight vs solar (r)", measure("Sunlight vs solar"))
k2.metric("Wind vs solar, monthly (r)", measure("Wind vs solar generation (monthly"))
k3.metric("Wind model R² (random forest)", f"{metrics.loc['Random forest', 'r2']:.2f}")
k4.metric("Temperature vs demand (r)", f"{demand['correlation']:.2f}")

tab_solar, tab_wind, tab_demand, tab_data = st.tabs(
    ["☀️ Solar and seasons (Pratik)", "🌬️ Wind and generation (Simon)",
     "🏠 Demand and temperature (Dhanashri)", "📋 Data"])

# ---------------------------------------------------------------- Pratik
with tab_solar:
    st.subheader("Does sunlight, cloud and season explain solar generation?")
    st.markdown(
        f"- Solar output follows sunlight closely (**r = {measure('Sunlight vs solar')}**).\n"
        f"- In summer, solar peaks at **{measure('Summer (Jun')}:00 Irish time** "
        f"(about **{measure('Summer solar at peak')} MW**).\n"
        f"- Clear middays give **{measure('Midday solar, 0')} MW** against "
        f"**{measure('Midday solar, 90')} MW** under heavy cloud.\n"
        f"- Wind and solar balance each other over the year (monthly **r = "
        f"{measure('Wind vs solar generation (monthly')}**): wind peaks in winter, solar in summer.")
    a, b = st.columns(2)
    with a:
        plot("p1")
        st.caption("Scatter: each point is one hour. A scatter plot shows the relationship between two "
                   "measures. Correlation does not prove sunlight is the only driver (time of day and "
                   "season also matter).")
    with b:
        plot("p2")
        st.caption("Heatmap of mean solar output by hour (Irish time) and month: when in the day and "
                   "year solar is produced.")
    a, b = st.columns(2)
    with a:
        plot("p3")
        st.caption("Bars compare a few cloud-cover groups at midday (11:00–14:00).")
    with b:
        plot("p4")
        st.caption("Monthly wind and solar generation: the two sources peak in opposite seasons.")
    plot("p5")
    st.caption("Map of the three weather sites, sized by monthly mean wind speed.")
    plot("p6")
    st.caption("Press play: the average solar day, month by month.")
    plot("p7")
    st.caption("Daily sunshine and solar generation through the year.")

# ---------------------------------------------------------------- Simon
with tab_wind:
    st.subheader("How well does wind speed at three sites predict Irish wind generation?")
    st.markdown(
        "Supervised machine learning (scikit-learn): a **linear regression** and a **random forest** "
        "learn from **January–October** and are tested on **November–December**, which they have "
        "not seen. Features: wind speed at 100 m in Cork, Galway and Donegal.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Linear regression R²", f"{metrics.loc['Linear regression', 'r2']:.3f}")
    m2.metric("Linear regression MAE", f"{metrics.loc['Linear regression', 'mae_mw']:.0f} MW")
    m3.metric("Random forest R²", f"{metrics.loc['Random forest', 'r2']:.3f}")
    m4.metric("Random forest MAE", f"{metrics.loc['Random forest', 'mae_mw']:.0f} MW")
    a, b = st.columns(2)
    with a:
        plot("s4")
        st.caption("Actual vs predicted wind generation on the test months. Points near the dashed "
                   "line are good predictions.")
    with b:
        plot("s5")
        st.caption("Which site's wind speed the random forest relies on most.")
    a, b = st.columns(2)
    with a:
        plot("s1")
        st.caption("Correlations between wind generation, availability and site wind speeds.")
    with b:
        plot("s2")
        st.caption("Generation vs availability, coloured by SNSP. Points below the line are wind "
                   "that was available but not used.")
    plot("s3")
    st.caption("Monthly wind generation (box plots) and mean unused wind (red).")

# ---------------------------------------------------------------- Dhanashri
with tab_demand:
    st.subheader("How does temperature affect electricity demand?")
    st.markdown(
        f"- On weekdays, colder hours mean higher demand (**r = {demand['correlation']:.3f}**).\n"
        f"- Cold weekdays use about **{stats['difference_mw']:.0f} MW more** than mild weekdays "
        f"(Welch t-test, t = {stats['t_statistic']:.1f}, p < 0.001).")
    plot("d1")
    st.caption("Temperature vs demand on weekdays (weekends removed so working-day patterns don't mix in).")
    a, b = st.columns(2)
    with a:
        plot("d2")
        st.caption("Demand on cold vs mild weekdays.")
    with b:
        plot("d3")
        st.caption("Average daily demand profile by season.")
    a, b = st.columns(2)
    with a:
        plot("d4")
        st.caption("Wind penetration (share of demand met by wind) by season.")
    with b:
        plot("d5")
        st.caption("Unused wind by month and hour.")

# ---------------------------------------------------------------- data
with tab_data:
    st.subheader("The joined hourly table")
    st.write("One row per hour of 2025 (UTC). Weather columns end in the site name; "
             "`dublin_` columns come from Met Éireann; `ie_` columns come from EirGrid.")
    months = st.multiselect("Months", list(range(1, 13)), default=[1],
                            format_func=lambda m: viz.MONTHS[m - 1])
    st.dataframe(hourly[hourly["month"].isin(months)], height=420)
