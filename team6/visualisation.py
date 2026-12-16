"""Step 4 - Visualisation: every chart in the project.

Pratik    : seaborn PNG (report) + interactive plotly HTML, incl. a site map and animations
Simon     : seaborn PNG charts of wind generation, unused wind and the wind models
Dhanashri : interactive plotly HTML charts of electricity demand and wind penetration

All files are saved in results/figures/. Each function returns its figure(s), so a notebook
can display them as well.
"""

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows (works on any machine)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from scipy.stats import gaussian_kde, pearsonr  # noqa: E402

from team6.ingestion import SITES as SITE_COORDS  # noqa: E402
from team6.utils.paths import figures_direct  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def save_png(fig, name, dpi=300):
    fig.savefig(figures_direct / f"{name}.png", dpi=dpi, bbox_inches="tight")


def save_html(fig, name):
    fig.write_html(figures_direct / f"{name}.html", include_plotlyjs="cdn")


# ================================================================ Pratik: solar, sunlight, cloud, seasons
WIND, SOLAR = "#257de0", "#f47230"
PRATIK_SEASON_COLORS = {"Winter": "#257de0", "Spring": "#00a888", "Summer": "#f47230", "Autumn": "#a2700f"}
PLOTLY_TEMPLATE = "plotly_white"


def set_pratik_style():
    sns.set_theme(style="whitegrid", context="notebook",
                  rc={"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})


def solar_vs_sunlight(hourly):
    """Scatter: sunlight (W/m²) vs IE solar generation (MW)."""
    r = hourly["shortwave_radiation_mean"].corr(hourly["ie_solar_generation"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=hourly, x="shortwave_radiation_mean", y="ie_solar_generation",
                    color=SOLAR, s=8, alpha=0.3, edgecolor=None, ax=ax)
    ax.set(title=f"More sunlight, more solar power (r = {r:.2f})",
           xlabel="Mean sunlight, 3 sites (W/m²)", ylabel="IE solar generation (MW)")
    save_png(fig, "pratik_1_solar_vs_sunlight")

    figp = px.scatter(hourly, x="shortwave_radiation_mean", y="ie_solar_generation", color="season",
                      color_discrete_map=PRATIK_SEASON_COLORS, opacity=0.5, template=PLOTLY_TEMPLATE,
                      hover_data={"time_utc": True, "cloud_cover_mean": True},
                      labels={"shortwave_radiation_mean": "Mean sunlight (W/m²)",
                              "ie_solar_generation": "IE solar generation (MW)", "season": "Season"},
                      title="Sunlight vs solar generation, each hour of 2025")
    save_html(figp, "pratik_1_solar_vs_sunlight")
    return fig, figp


def solar_heatmap(table):
    """Heatmap: average solar generation by hour of day and month."""
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(table, cmap="Oranges", ax=ax, cbar_kws={"label": "MW"},
                xticklabels=MONTHS, linewidths=0)
    ax.invert_yaxis()
    ax.set(title="Solar power follows daylight: midday and summer",
           xlabel="Month", ylabel="Hour of day (Irish time)")
    save_png(fig, "pratik_2_solar_heatmap")

    figp = px.imshow(table, x=MONTHS, y=table.index, origin="lower", color_continuous_scale="Oranges",
                     aspect="auto", template=PLOTLY_TEMPLATE,
                     labels={"x": "Month", "y": "Hour of day", "color": "MW"},
                     title="Average IE solar generation by hour and month")
    save_html(figp, "pratik_2_solar_heatmap")
    return fig, figp


def solar_by_cloud_chart(table):
    """Bar chart: midday solar generation in cloud-cover bands."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=table, x="cloud_band", y="mean_mw", color=SOLAR, width=0.6, ax=ax)
    ax.grid(axis="x", visible=False)
    ax.set(title="Cloudier middays give less solar power",
           xlabel="Mean cloud cover, 3 sites (11:00–14:00)", ylabel="Mean IE solar generation (MW)")
    save_png(fig, "pratik_3_solar_by_cloud")
    return fig


def monthly_wind_solar_chart(table):
    """Lines: monthly mean wind and solar generation on the same MW axis."""
    long = table.melt(id_vars="month", var_name="source", value_name="mw")
    long["source"] = long["source"].map({"ie_wind_generation": "Wind", "ie_solar_generation": "Solar"})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data=long, x="month", y="mw", hue="source", palette={"Wind": WIND, "Solar": SOLAR},
                 marker="o", linewidth=2, ax=ax)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_ylim(0)
    ax.set(title="Wind peaks in winter, solar in summer", xlabel="Month", ylabel="Mean generation (MW)")
    ax.legend(title=None, frameon=False)
    save_png(fig, "pratik_4_monthly_wind_solar")

    figp = px.line(long, x="month", y="mw", color="source", markers=True, template=PLOTLY_TEMPLATE,
                   color_discrete_map={"Wind": WIND, "Solar": SOLAR},
                   labels={"month": "Month", "mw": "Mean generation (MW)", "source": ""},
                   title="IE wind and solar generation by month, 2025")
    figp.update_xaxes(tickvals=list(range(1, 13)), ticktext=MONTHS)
    save_html(figp, "pratik_4_monthly_wind_solar")
    return fig, figp


def _site_monthly(hourly):
    """Monthly mean wind, sunlight and cloud for each site, with its map position."""
    frames = []
    for site, (lat, lon) in SITE_COORDS.items():
        g = (hourly.groupby("month")
             .agg(wind_kmh=(f"wind_speed_100m_{site}", "mean"),
                  sunlight_wm2=(f"shortwave_radiation_{site}", "mean"),
                  cloud_pct=(f"cloud_cover_{site}", "mean"))
             .round(1).reset_index())
        g["site"], g["lat"], g["lon"] = site.title(), lat, lon
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    df["month_name"] = df["month"].map(lambda m: MONTHS[m - 1])
    return df


def site_map(hourly):
    """Interactive map of the 3 weather sites, month by month (press play).

    Bubble size = average wind speed, colour = average sunlight.
    """
    df = _site_monthly(hourly)
    args = dict(lat="lat", lon="lon", size="wind_kmh", color="sunlight_wm2", hover_name="site",
                hover_data={"wind_kmh": True, "sunlight_wm2": True, "cloud_pct": True,
                            "lat": False, "lon": False, "month_name": False},
                animation_frame="month_name", category_orders={"month_name": MONTHS},
                size_max=45, zoom=5.4, center={"lat": 53.4, "lon": -8.2}, height=620,
                color_continuous_scale="Oranges",
                range_color=[0, df["sunlight_wm2"].max()],
                labels={"wind_kmh": "Wind speed (km/h)", "sunlight_wm2": "Sunlight (W/m²)",
                        "cloud_pct": "Cloud cover (%)", "month_name": "Month"},
                title="Our 3 weather sites by month: bubble = wind speed, colour = sunlight")
    if hasattr(px, "scatter_map"):  # plotly >= 5.24
        figp = px.scatter_map(df, map_style="carto-positron", **args)
    else:
        figp = px.scatter_mapbox(df, mapbox_style="carto-positron", **args)
    save_html(figp, "pratik_5_site_map")
    return figp


def solar_day_animation(hourly):
    """Animated line: the average solar day, changing month by month (press play)."""
    df = hourly.groupby(["month", "hour"])["ie_solar_generation"].mean().round(1).reset_index()
    df["month_name"] = df["month"].map(lambda m: MONTHS[m - 1])
    figp = px.line(df, x="hour", y="ie_solar_generation", animation_frame="month_name",
                   category_orders={"month_name": MONTHS}, markers=True, template=PLOTLY_TEMPLATE,
                   range_y=[0, df["ie_solar_generation"].max() * 1.1], range_x=[0, 23],
                   color_discrete_sequence=[SOLAR],
                   labels={"hour": "Hour of day (Irish time)", "ie_solar_generation": "Mean IE solar generation (MW)",
                           "month_name": "Month"},
                   title="The average solar day through the year (press play)")
    save_html(figp, "pratik_6_solar_day_animation")
    return figp


def daily_sun_explorer(hourly):
    """Daily sunlight (top) and IE solar generation (bottom) with zoom buttons."""
    daily = (hourly.set_index("time_utc")
             .resample("D")[["shortwave_radiation_mean", "ie_solar_generation", "cloud_cover_mean"]]
             .mean().round(1).reset_index())
    figp = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                         subplot_titles=("Daily mean sunlight, 3 sites (W/m²)", "Daily mean IE solar generation (MW)"))
    figp.add_trace(go.Scatter(x=daily["time_utc"], y=daily["shortwave_radiation_mean"], name="Sunlight",
                              line={"color": "#f2a600", "width": 1.5},
                              customdata=daily["cloud_cover_mean"],
                              hovertemplate="%{x|%d %b}: %{y} W/m²<br>cloud %{customdata}%<extra></extra>"),
                   row=1, col=1)
    figp.add_trace(go.Scatter(x=daily["time_utc"], y=daily["ie_solar_generation"], name="Solar generation",
                              line={"color": SOLAR, "width": 1.5},
                              hovertemplate="%{x|%d %b}: %{y} MW<extra></extra>"), row=2, col=1)
    figp.update_xaxes(rangeselector={"buttons": [
        {"count": 7, "label": "1 week", "step": "day", "stepmode": "backward"},
        {"count": 1, "label": "1 month", "step": "month", "stepmode": "backward"},
        {"count": 3, "label": "3 months", "step": "month", "stepmode": "backward"},
        {"step": "all", "label": "All year"}], "x": 0, "y": 1.02, "yanchor": "bottom"}, row=1, col=1)
    figp.update_xaxes(rangeslider={"visible": True, "thickness": 0.06}, row=2, col=1)
    figp.update_layout(template=PLOTLY_TEMPLATE, height=650, showlegend=False, margin={"t": 90},
                       title="Explore 2025 day by day: sunny days give solar power")
    save_html(figp, "pratik_7_daily_sun_explorer")
    return figp

# ================================================================ Simon: wind generation and models
def set_simon_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15,
                  rc={"figure.dpi": 120, "savefig.dpi": 300, "grid.alpha": 0.25})


def wind_correlation_heatmap(corr):
    """Correlation between wind generation / availability and wind speed at each site."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set(title="Correlation of Wind Generation with Wind Speed at Each Site")
    plt.tight_layout()
    save_png(fig, "Wind_Correlation_Heatmap")
    return fig


def wind_generation_vs_availability(hourly):
    """Each hour: wind availability vs generation, coloured by SNSP (dashed line = all wind used)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    max_wind = max(hourly["ie_wind_availability"].max(), hourly["ie_wind_generation"].max())
    sns.scatterplot(data=hourly.sort_values("snsp"), x="ie_wind_availability", y="ie_wind_generation",
                    hue="snsp", palette="viridis", alpha=0.85, s=16, ax=ax)
    ax.plot([0, max_wind], [0, max_wind], "k--", linewidth=1.3)
    ax.set(title="Wind Generation and Availability with SNSP Levels",
           xlabel="Wind Availability (MW)", ylabel="Wind Generation (MW)")
    plt.tight_layout()
    save_png(fig, "Wind_Generation_vs_Availability")
    return fig


def unused_wind_chart_monthly(hourly, monthly_unused):
    """Box plot of wind generation per month + mean unused wind per month."""
    df = hourly.assign(month_name=hourly["month"].apply(lambda m: MONTHS[m - 1]))
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="month_name", y="ie_wind_generation", order=MONTHS, ax=ax, fliersize=2,
                width=0.5, color="blue", saturation=0.35, label="Wind Generation (MW)")
    sns.lineplot(data=monthly_unused, x="month_name", y="ie_wind_unused_mw", marker="o", linewidth=2,
                 ax=ax, color="r", label="Unused Wind (MW)")
    ax.fill_between(monthly_unused["month_name"], monthly_unused["ie_wind_unused_mw"], color="r", alpha=0.7)
    ax.set(title="Monthly IE Wind Generation and Unused Wind Power (2025)",
           xlabel="Month (2025)", ylabel="Power (MW)")
    ax.legend(loc="upper right", frameon=True)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_png(fig, "Unused_Wind")
    return fig


def model_actual_vs_predicted(test_df, metrics):
    """Actual vs predicted wind generation on the test months, for both models."""
    fig, ax = plt.subplots(2, figsize=(10, 10))
    panels = [("linear_y_predict", "Linear Regression", "orange", 0),
              ("rf_y_predict", "Random Forest", "blueviolet", 1)]
    for column, name, color, i in panels:
        lim = [min(test_df["ie_wind_generation"].min(), test_df[column].min()),
               max(test_df["ie_wind_generation"].max(), test_df[column].max())]
        sns.scatterplot(data=test_df, x="ie_wind_generation", y=column, ax=ax[i], color=color)
        ax[i].plot(lim, lim, "k--", linewidth=1.3)
        row = metrics.iloc[i]
        ax[i].text(0.70, 0.18, f"$R^2$={row['r2']:.2f}", fontsize=18, transform=ax[i].transAxes)
        ax[i].text(0.70, 0.06, f"MAE={row['mae_mw']:.2f}", fontsize=18, transform=ax[i].transAxes)
        ax[i].set(title=f"Actual vs Predicted Values for {name}", xlabel="Actual", ylabel="Predicted")
    sns.despine()
    plt.tight_layout()
    save_png(fig, "Linear_vs_RF_Regression")
    return fig


def rf_feature_importance(importance):
    """Which site's wind speed the random forest relies on most."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["limegreen" if i == 0 else "cornflowerblue" for i in range(len(importance))]
    sns.barplot(data=importance, x="Importance (%)", y="Site", palette=colors, hue="Site",
                width=0.5, ax=ax)
    for i, val in enumerate(importance["Importance (%)"]):
        ax.text(val + 0.4, i, f"{val:.1f}%", va="center", fontweight="bold", fontsize=17)
    ax.set(title="Random Forest Feature Importance", xlabel="Importance (%)", ylabel="Site")
    sns.despine()
    plt.tight_layout()
    save_png(fig, "RF_Feature_Importance")
    return fig


# ================================================================ Dhanashri: electricity demand (plotly)
SEASON_COLORS = {
    "Winter": "#2563EB",
    "Spring": "#10B981",
    "Summer": "#EAB308",
    "Autumn": "#EA580C"
}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]


def temperature_demand_chart(data):

    df = data.copy()

    df['hour_utc'] = pd.to_datetime(df['hour_utc'])

    season_map = {
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
    }

    df['season'] = df['hour_utc'].dt.month.map(season_map)

    correlation, p_value = pearsonr(
        df['temperature'], df['demand']
    )

    fig = px.scatter(
        df,
        x='temperature',
        y='demand',
        color='season',
        color_discrete_map=SEASON_COLORS,
        category_orders={'season': SEASON_ORDER},
        marginal_x='histogram',
        marginal_y='histogram',
        hover_data={
            'hour_utc': '|%d %b %Y',
            'temperature': ':.2f',
            'demand': ':.2f'
        },
        labels={
            'temperature': 'Mean Dublin Temperature (°C)',
            'demand': 'Mean Ireland Electricity Demand (MW)',
            'season': 'Season',
            'hour_utc': 'Date'
        },
        opacity=0.75
    )

    slope, intercept = np.polyfit(
        df['temperature'], df['demand'], 1
    )

    x = np.linspace(
        df['temperature'].min(),
        df['temperature'].max(),
        100
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=slope * x + intercept,
            mode='lines',
            name='Linear trend',
            line=dict(
                color='#334155',
                width=2,
                dash='dash'
            )
        ),
        row=1,
        col=1
    )

    fig.update_layout(
        title=dict(
            text=(
                "Temperature and Electricity Demand in Ireland"
                f"<br><sup>2025 weekdays | Pearson r = {correlation:.3f} | n = {len(df)}</sup>"
            ),
            x=0.02
        ),
        template='plotly_white',
        width=1000,
        height=650,
        font=dict(family='Arial', size=13),
        legend_title_text='Season',
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
        margin=dict(l=80, r=50, t=100, b=110)
    )

    return fig


def cold_mild_chart(data):

    df = data.copy()

    cold = df[df['category'] == 'Cold']['demand']
    mild = df[df['category'] == 'Mild']['demand']

    difference = cold.mean() - mild.mean()
    percentage = difference / mild.mean() * 100

    fig = go.Figure()

    colors = {
        'Cold': '#2563EB',
        'Mild': '#F59E0B'
    }

    for category in ['Cold', 'Mild']:

        group = df[df['category'] == category]

        fig.add_trace(go.Violin(
            x=group['demand'],
            y=[category] * len(group),
            name=category,
            orientation='h',
            side='positive',
            box_visible=True,
            meanline_visible=True,
            points='all',
            jitter=0.25,
            pointpos=-0.8,
            line_color=colors[category],
            opacity=0.8,
            customdata=group['hour_utc'],
            hovertemplate=(
                'Date: %{customdata}<br>'
                'Demand: %{x:.2f} MW'
                '<extra></extra>'
            )
        ))

    fig.update_layout(
        title=dict(
            text=(
                "The Cold Weather Demand Premium"
                f"<br><sup>Cold weekdays recorded "
                f"{percentage:.2f}% higher average demand</sup>"
            ),
            x=0.02
        ),
        template='plotly_white',
        width=1000,
        height=500,
        xaxis_title='Mean Daily Electricity Demand (MW)',
        yaxis_title='Temperature Category',
        showlegend=False,
        font=dict(family='Arial', size=13),
        margin=dict(l=80, r=50, t=120, b=70)
    )

    fig.add_annotation(
        x=0.98,
        y=1.08,
        xref='paper',
        yref='paper',
        text=f"Mean demand difference: {difference:.2f} MW",
        showarrow=False,
        font=dict(size=14, color='#334155'),
        bgcolor='#F1F5F9',
        borderpad=8
    )

    return fig


def seasonal_demand_chart(data):

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=SEASON_ORDER,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.16,
        horizontal_spacing=0.10
    )

    for i, season in enumerate(SEASON_ORDER):

        group = data[
            data['season'] == season
        ].sort_values('hour_of_day')

        row = i // 2 + 1
        col = i % 2 + 1

        peak = group.loc[group['ie_demand'].idxmax()]

        peak_hour = int(peak['hour_of_day'])
        peak_demand = peak['ie_demand']

        fig.add_trace(
            go.Scatter(
                x=group['hour_of_day'],
                y=group['ie_demand'],
                mode='lines',
                name=season,
                line=dict(
                    color=SEASON_COLORS[season],
                    width=3
                ),
                fill='tozeroy',
                opacity=0.85,
                hovertemplate=(
                    'Hour: %{x}:00 UTC<br>'
                    'Mean demand: %{y:.2f} MW'
                    '<extra></extra>'
                )
            ),
            row=row,
            col=col
        )

        fig.add_trace(
            go.Scatter(
                x=[peak_hour],
                y=[peak_demand],
                mode='markers',
                marker=dict(
                    size=10,
                    color=SEASON_COLORS[season],
                    line=dict(color='white', width=2)
                )
            ),
            row=row,
            col=col
        )

        peak_label = "{:02d}:00<br>{:,.0f} MW".format(
            peak_hour, peak_demand
        )

        fig.add_annotation(
            x=peak_hour,
            y=peak_demand,
            text=peak_label,
            showarrow=True,
            arrowhead=2,
            ax=-35,
            ay=-35,
            font=dict(size=11),
            row=row,
            col=col
        )

    fig.update_xaxes(
        range=[0, 23],
        tickvals=[0, 6, 12, 18, 23],
        ticktext=['00:00', '06:00', '12:00',
                  '18:00', '23:00']
    )

    fig.update_yaxes(
        range=[0, data['ie_demand'].max() * 1.18],
        matches='y'
    )

    fig.update_xaxes(
        title_text='Hour of Day (UTC)',
        row=2
    )

    fig.update_yaxes(
        title_text='Mean Demand (MW)',
        col=1
    )

    fig.update_layout(
        title=dict(
            text=(
                "Ireland's Seasonal Energy Rhythm"
                "<br><sup>Average hourly electricity "
                "demand across four seasons | 2025</sup>"
            ),
            x=0.02
        ),
        template='plotly_white',
        width=1000,
        height=700,
        showlegend=False,
        font=dict(family='Arial', size=13),
        margin=dict(l=80, r=50, t=120, b=70)
    )

    return fig


def wind_penetration_chart(data):

    fig = go.Figure()

    x = np.linspace(
        data['ie_wind_penetration'].min(),
        data['ie_wind_penetration'].max(),
        300
    )

    for i, season in enumerate(SEASON_ORDER):

        values = data.loc[
            data['season'] == season,
            'ie_wind_penetration'
        ].dropna()

        density = gaussian_kde(values)(x)

        density = density / density.max() * 0.85

        baseline = 3 - i

        median = values.median()

        fig.add_trace(go.Scatter(
            x=x,
            y=np.full(len(x), baseline),
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter(
            x=x,
            y=baseline + density,
            mode='lines',
            name=season,
            fill='tonexty',
            line=dict(
                color=SEASON_COLORS[season],
                width=2.5
            ),
            opacity=0.75,
            hovertemplate=(
                season +
                '<br>Wind penetration: %{x:.1f}%'
                '<extra></extra>'
            )
        ))

        fig.add_shape(
            type='line',
            x0=median,
            x1=median,
            y0=baseline,
            y1=baseline + 0.65,
            line=dict(
                color='#334155',
                width=2,
                dash='dash'
            )
        )

        fig.add_annotation(
            x=median,
            y=baseline + 0.92,
            text='Median: {:.1f}%'.format(median),
            showarrow=False,
            font=dict(size=11)
        )

    fig.update_layout(
        title=dict(
            text=(
                "Seasonal Wind Penetration in Ireland"
                "<br><sup>Distribution of hourly wind "
                "penetration across seasons | 2025</sup>"
            ),
            x=0.02
        ),
        template='plotly_white',
        width=1000,
        height=600,
        xaxis_title='Wind Penetration (%)',
        yaxis=dict(
            tickvals=[3, 2, 1, 0],
            ticktext=SEASON_ORDER,
            range=[-0.15, 4.2],
            showgrid=False
        ),
        showlegend=False,
        font=dict(family='Arial', size=13),
        margin=dict(l=100, r=50, t=100, b=70)
    )

    return fig


def unused_wind_chart(data):

    month_names = [
        'Jan', 'Feb', 'Mar', 'Apr',
        'May', 'Jun', 'Jul', 'Aug',
        'Sep', 'Oct', 'Nov', 'Dec'
    ]

    heatmap_data = data.pivot(
        index='month',
        columns='hour_of_day',
        values='ie_wind_unused_mw'
    ).reindex(
        index=range(1, 13),
        columns=range(24)
    )

    peak = data.loc[
        data['ie_wind_unused_mw'].idxmax()
    ]

    peak_month = month_names[int(peak['month']) - 1]
    peak_hour = int(peak['hour_of_day'])
    peak_gap = peak['ie_wind_unused_mw']

    fig = go.Figure(go.Heatmap(
        z=heatmap_data.values,
        x=list(range(24)),
        y=month_names,
        colorscale='Teal',
        xgap=2,
        ygap=2,
        colorbar=dict(
            title='Mean gap (MW)'
        ),
        hovertemplate=(
            'Month: %{y}<br>'
            'Hour: %{x}:00 UTC<br>'
            'Mean gap: %{z:.2f} MW'
            '<extra></extra>'
        )
    ))

    fig.add_trace(go.Scatter(
        x=[peak_hour],
        y=[peak_month],
        mode='markers',
        marker=dict(
            symbol='square-open',
            size=24,
            color='#F59E0B',
            line=dict(width=3)
        ),
        name='Largest average gap',
        hoverinfo='skip'
    ))

    subtitle = (
        "Largest average gap: {} at {:02d}:00 UTC"
        " | {:.2f} MW"
    ).format(peak_month, peak_hour, peak_gap)

    fig.update_layout(
        title=dict(
            text=(
                "When Is the Wind Availability–Generation Gap Largest?"
                "<br><sup>" + subtitle + "</sup>"
            ),
            x=0.02
        ),
        template='plotly_white',
        width=1000,
        height=600,
        xaxis_title='Hour of Day (UTC)',
        yaxis_title='Month',
        showlegend=False,
        font=dict(family='Arial', size=13),
        margin=dict(l=80, r=80, t=110, b=70)
    )

    fig.update_xaxes(
        tickvals=list(range(24)),
        ticktext=[
            "{:02d}:00".format(h)
            for h in range(24)
        ],
        tickangle=-45
    )

    fig.update_yaxes(
        autorange='reversed'
    )

    return fig


# ================================================================ run every chart
def make_all(hourly, solar, wind, demand):
    """Create every chart (used by run_pipeline). Returns the chart file names."""
    set_pratik_style()
    solar_df = solar["solar"]
    solar_vs_sunlight(solar_df)
    solar_heatmap(solar["solar_table"])
    solar_by_cloud_chart(solar["cloud"])
    monthly_wind_solar_chart(solar["monthly"])
    site_map(solar_df)
    solar_day_animation(solar_df)
    daily_sun_explorer(solar_df)
    plt.close("all")

    set_simon_style()
    wind_correlation_heatmap(wind["correlations"])
    wind_generation_vs_availability(hourly)
    unused_wind_chart_monthly(hourly, wind["monthly_unused"])
    model_actual_vs_predicted(wind["test_df"], wind["metrics"])
    rf_feature_importance(wind["importance"])
    plt.close("all")

    charts = demand["chart_data"]
    save_html(temperature_demand_chart(charts["temperature_demand"]), "temperature_demand")
    save_html(cold_mild_chart(charts["cold_mild"]), "cold_mild_demand")
    save_html(seasonal_demand_chart(charts["seasonal_demand"]), "seasonal_demand")
    save_html(wind_penetration_chart(charts["wind_penetration"]), "wind_penetration")
    save_html(unused_wind_chart(charts["unused_wind"]), "unused_wind")

    return sorted(p.name for p in figures_direct.iterdir() if p.suffix in (".png", ".html"))
