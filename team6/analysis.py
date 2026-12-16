"""Step 3 - Analysis: statistics, tests and models on the joined table.

Pratik    : solar generation vs sunlight, cloud and seasons; wind/solar complementarity
Simon     : wind speed at the 3 sites vs wind generation; linear regression vs random forest
Dhanashri : temperature vs electricity demand (Pearson r, Welch t-test); seasonal demand;
            wind penetration; unused wind

Every result table is saved as a CSV in results/outputs/.
"""

import pandas as pd
from scipy.stats import pearsonr, ttest_ind
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from team6.preprocessing import SEASON_MAP, SITES
from team6.utils.paths import outputs_direct


def _save(df, name, index=False):
    df.to_csv(outputs_direct / f"{name}.csv", index=index)
    return df


# ================================================================ Pratik: solar and seasons
def prepare_solar_data(hourly):
    """Pratik's working copy of the joined table.

    Adds the 3-site means if missing, and hour / month / season in Irish local time,
    because people and the sun follow the local clock (the joined table uses UTC).
    """
    df = hourly.copy()
    for var in ["wind_speed_100m", "shortwave_radiation", "cloud_cover"]:
        if f"{var}_mean" not in df:
            df[f"{var}_mean"] = df[[f"{var}_{s}" for s in SITES]].mean(axis=1).round(2)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True)
    local = df["hour_utc"].dt.tz_convert("Europe/Dublin")
    df["time_utc"] = df["hour_utc"]
    df["hour"] = local.dt.hour
    df["month"] = local.dt.month
    df["season"] = df["month"].map(SEASON_MAP)
    return df.sort_values("hour_utc").reset_index(drop=True)


def solar_by_hour_month(solar):
    """Average solar generation for each hour of the day in each month (heatmap data)."""
    table = solar.pivot_table(index="hour", columns="month", values="ie_solar_generation", aggfunc="mean").round(1)
    table.reset_index().to_csv(outputs_direct / "pratik_solar_by_hour_month.csv", index=False)
    return table


def solar_by_cloud(solar):
    """Midday (11:00-14:00) solar generation in bands of cloud cover."""
    midday = solar[solar["hour"].between(11, 14)].copy()
    midday["cloud_band"] = pd.cut(midday["cloud_cover_mean"], bins=[-1, 25, 50, 75, 90, 100],
                                  labels=["0–25%", "25–50%", "50–75%", "75–90%", "90–100%"])
    out = (midday.groupby("cloud_band", observed=True)["ie_solar_generation"]
           .agg(mean_mw="mean", hours="count").round(1).reset_index())
    return _save(out, "pratik_solar_by_cloud")


def monthly_wind_solar(solar):
    """Monthly mean wind and solar generation: do they complement each other?"""
    out = solar.groupby("month")[["ie_wind_generation", "ie_solar_generation"]].mean().round(1).reset_index()
    return _save(out, "pratik_monthly_wind_solar")


def solar_summary(solar, solar_table, cloud, monthly):
    """Headline numbers for the report."""
    summer_peak = solar_table.loc[:, [6, 7]].mean(axis=1)
    summary = pd.DataFrame([
        ["Sunlight vs solar generation (hourly r)",
         round(solar["shortwave_radiation_mean"].corr(solar["ie_solar_generation"]), 2)],
        ["Wind vs solar generation (hourly r)",
         round(solar["ie_wind_generation"].corr(solar["ie_solar_generation"]), 2)],
        ["Wind vs solar generation (monthly r)",
         round(monthly["ie_wind_generation"].corr(monthly["ie_solar_generation"]), 2)],
        ["Summer (Jun–Jul) solar peak hour (Irish time)", int(summer_peak.idxmax())],
        ["Summer solar at peak hour (MW)", round(summer_peak.max())],
        ["Midday solar, 0–25% cloud (MW)", cloud["mean_mw"].iloc[0]],
        ["Midday solar, 90–100% cloud (MW)", cloud["mean_mw"].iloc[-1]],
    ], columns=["measure", "value"], dtype=object)
    return _save(summary, "pratik_summary")


def run_solar_analysis(hourly):
    solar = prepare_solar_data(hourly)
    solar_table = solar_by_hour_month(solar)
    cloud = solar_by_cloud(solar)
    monthly = monthly_wind_solar(solar)
    summary = solar_summary(solar, solar_table, cloud, monthly)
    return {"solar": solar, "solar_table": solar_table, "cloud": cloud, "monthly": monthly, "summary": summary}


# ================================================================ Simon: wind model
WIND_FEATURES = ["wind_speed_100m_cork", "wind_speed_100m_galway", "wind_speed_100m_donegal"]
WIND_TARGET = "ie_wind_generation"


def wind_correlations(hourly):
    """Correlation between wind generation / availability and wind speed at each site."""
    features = ["ie_wind_generation", "ie_wind_availability"] + WIND_FEATURES + ["wind_speed_100m_mean"]
    corr = hourly[features].corr()
    _save(corr.round(3), "simon_wind_correlations", index=True)
    return corr


def wind_models(hourly, random_state=42):
    """Predict IE wind generation from the 3 sites' wind speed.

    Train on January-October, test on November-December (unseen months; no shuffling,
    because this is time-series data). Linear regression vs random forest.
    """
    train_df = hourly[hourly["month"] <= 10].dropna(subset=WIND_FEATURES + [WIND_TARGET])
    test_df = hourly[hourly["month"] > 10].dropna(subset=WIND_FEATURES + [WIND_TARGET]).copy()
    X_train, y_train = train_df[WIND_FEATURES], train_df[WIND_TARGET]
    X_test, y_test = test_df[WIND_FEATURES], test_df[WIND_TARGET]

    linear = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(random_state=random_state).fit(X_train, y_train)
    test_df["linear_y_predict"] = linear.predict(X_test)
    test_df["rf_y_predict"] = rf.predict(X_test)

    metrics = pd.DataFrame([
        {"model": "Linear regression", "r2": r2_score(y_test, test_df["linear_y_predict"]),
         "mae_mw": mean_absolute_error(y_test, test_df["linear_y_predict"])},
        {"model": "Random forest", "r2": r2_score(y_test, test_df["rf_y_predict"]),
         "mae_mw": mean_absolute_error(y_test, test_df["rf_y_predict"])},
    ]).round(3)
    importance = pd.DataFrame({"Site": ["Cork", "Galway", "Donegal"],
                               "Importance (%)": rf.feature_importances_ * 100}
                              ).sort_values("Importance (%)", ascending=False)

    _save(metrics, "simon_wind_model_metrics")
    _save(importance.round(2), "simon_rf_feature_importance")
    predictions = test_df[["hour_utc", WIND_TARGET, "linear_y_predict", "rf_y_predict"]].copy()
    predictions[["linear_y_predict", "rf_y_predict"]] = predictions[["linear_y_predict", "rf_y_predict"]].round(1)
    _save(predictions, "simon_wind_model_predictions")
    return {"metrics": metrics, "test_df": test_df, "importance": importance}


def monthly_unused_wind(hourly):
    """Mean unused wind (availability - generation) per month."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df = hourly.assign(month_name=hourly["month"].apply(lambda m: month_names[m - 1]))
    out = (df.groupby("month_name", sort=False)["ie_wind_unused_mw"].mean()
           .reindex(month_names).reset_index())
    return _save(out.round(1), "simon_monthly_unused_wind")


def run_wind_analysis(hourly):
    results = wind_models(hourly)
    results["correlations"] = wind_correlations(hourly)
    results["monthly_unused"] = monthly_unused_wind(hourly)
    return results


# ================================================================ Dhanashri: electricity demand
DEMAND_COLUMNS = ["hour_utc", "ie_demand", "dublin_temp", "ie_wind_generation", "ie_wind_availability",
                  "ie_wind_unused_mw", "ie_wind_penetration", "season", "month", "hour_of_day", "is_weekend"]


def load_demand_data(hourly):
    """The columns Dhanashri's analysis uses, from the joined hourly table."""
    df = hourly[DEMAND_COLUMNS].copy()
    df["hour_utc"] = pd.to_datetime(df["hour_utc"])
    return df


def validate_analysis_data(df):
    """Checks: 8,760 unique hours."""
    assert len(df) == 8760
    assert df["hour_utc"].is_unique
    print(f"  demand data: {df.shape}, missing values: {int(df.isnull().sum().sum())}")


def temperature_demand_analysis(df):
    """Daily mean temperature vs daily mean demand, on weekdays (weekends use less electricity)."""
    daily = df.set_index("hour_utc").resample("D").agg(
        temperature=("dublin_temp", "mean"),
        demand=("ie_demand", "mean"),
    ).reset_index()
    daily["day_of_week"] = daily["hour_utc"].dt.day_of_week
    weekdays = daily[daily["day_of_week"] < 5].copy()
    correlation, p_value = pearsonr(weekdays["temperature"], weekdays["demand"])
    print(f"  weekdays: {len(weekdays)}, Pearson r = {correlation:.4f}, p = {p_value:.3g}")
    return weekdays, correlation, p_value


def cold_mild_analysis(weekdays):
    """Welch's t-test: demand on cold weekdays (< 7 °C) vs mild weekdays (>= 12 °C)."""
    cold = weekdays[weekdays["temperature"] < 7].copy()
    mild = weekdays[weekdays["temperature"] >= 12].copy()
    t_stat, p_value = ttest_ind(cold["demand"], mild["demand"], equal_var=False)
    difference = cold["demand"].mean() - mild["demand"].mean()
    print(f"  cold days {len(cold)} vs mild days {len(mild)}: +{difference:.1f} MW, "
          f"t = {t_stat:.3f}, p = {p_value:.3g}")
    stats = {"cold_days": len(cold), "mild_days": len(mild),
             "cold_mean_mw": cold["demand"].mean(), "mild_mean_mw": mild["demand"].mean(),
             "difference_mw": difference, "t_statistic": t_stat, "p_value": p_value}
    return cold, mild, stats


def prepare_chart_data(df, weekdays, cold, mild):
    """The five tables behind Dhanashri's charts."""
    temperature_demand = weekdays[["hour_utc", "temperature", "demand"]].copy()

    cold_data = cold[["hour_utc", "demand"]].copy()
    cold_data["category"] = "Cold"
    mild_data = mild[["hour_utc", "demand"]].copy()
    mild_data["category"] = "Mild"
    cold_mild = pd.concat([cold_data, mild_data], ignore_index=True)

    seasonal_demand = df.groupby(["season", "hour_of_day"], as_index=False)["ie_demand"].mean()
    wind_penetration = df[["hour_utc", "season", "ie_wind_penetration"]].copy()
    unused_wind = df.groupby(["month", "hour_of_day"], as_index=False)["ie_wind_unused_mw"].mean()

    return {"temperature_demand": temperature_demand, "cold_mild": cold_mild,
            "seasonal_demand": seasonal_demand, "wind_penetration": wind_penetration,
            "unused_wind": unused_wind}


def run_demand_analysis(hourly):
    df = load_demand_data(hourly)
    validate_analysis_data(df)
    weekdays, correlation, p_value = temperature_demand_analysis(df)
    cold, mild, stats = cold_mild_analysis(weekdays)
    chart_data = prepare_chart_data(df, weekdays, cold, mild)
    for name, data in chart_data.items():
        _save(data, name)
    stats_table = pd.DataFrame([{"weekday_pearson_r": correlation, "weekday_p_value": p_value, **stats}])
    _save(stats_table, "dhanashri_demand_statistics")
    return {"chart_data": chart_data, "correlation": correlation, "stats": stats}
