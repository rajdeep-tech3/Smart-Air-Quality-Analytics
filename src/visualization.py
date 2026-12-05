"""Chart functions.

* Functions starting with ``plot_`` use Matplotlib / Seaborn (static images for
  notebooks and the reports/figures folder).
* Functions starting with ``px_`` use Plotly (interactive charts for Streamlit).

Every function takes a DataFrame with standard column names and returns a figure.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.data_loader import PROJECT_ROOT
from src.feature_engineering import get_season

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
LABELS = {
    "pm25": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)", "no2": "NO2", "so2": "SO2", "co": "CO", "o3": "O3",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)", "wind_speed": "Wind speed",
    "rainfall": "Rainfall (mm)", "aqi": "AQI",
}
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
sns.set_theme(style="whitegrid")


def label_of(column):
    """Readable axis label for a standard column name."""
    return LABELS.get(column, column)


def save_figure(fig, filename, footnote=None, folder=FIGURES_DIR):
    """Save a Matplotlib figure to reports/figures/ (optionally with a footnote) and close it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if footnote:
        fig.text(0.5, 0.005, footnote, ha="center", va="bottom", fontsize=8, color="firebrick")
    path = folder / filename
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def _with_month_and_season(df):
    data = df.copy()
    data["month"] = data["date"].dt.month
    data["season"] = data["month"].map(get_season)
    return data


# ------------------------------------------------------------------ Matplotlib

def plot_city_bar(df, column="pm25"):
    """Bar chart of the average value of `column` for each city."""
    means = df.groupby("city")[column].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=means.index, y=means.values, hue=means.index, legend=False, ax=ax, palette="viridis")
    ax.set(title=f"Average {label_of(column)} by city", xlabel="City", ylabel=label_of(column))
    return fig


def plot_timeseries(df, city, column="pm25"):
    """Line chart of daily values with a 7-day rolling average for one city."""
    data = df[df["city"] == city].sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(data["date"], data[column], alpha=0.35, label="Daily")
    ax.plot(data["date"], data[column].rolling(7, min_periods=3).mean(), label="7-day average")
    ax.set(title=f"{label_of(column)} over time - {city}", xlabel="Date", ylabel=label_of(column))
    ax.legend()
    return fig


def plot_monthly_trend(df, column="pm25"):
    """Line chart of the average monthly value for each city (seasonal pattern)."""
    data = _with_month_and_season(df)
    monthly = data.groupby(["month", "city"])[column].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(data=monthly, x="month", y=column, hue="city", marker="o", ax=ax)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)
    ax.set(title=f"Monthly average {label_of(column)}", xlabel="Month", ylabel=label_of(column))
    return fig


def plot_histogram(df, column="pm25"):
    """Histogram showing how values of `column` are distributed."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df[column].dropna(), bins=40, kde=True, ax=ax, color="steelblue")
    ax.set(title=f"Distribution of {label_of(column)}", xlabel=label_of(column), ylabel="Number of days")
    return fig


def plot_boxplot_by_city(df, column="pm25"):
    """Box plot of `column` for every city (shows median, spread and extreme days)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="city", y=column, hue="city", legend=False, ax=ax, palette="Set2")
    ax.set(title=f"{label_of(column)} by city", xlabel="City", ylabel=label_of(column))
    return fig


def plot_seasonal_boxplot(df, column="pm25"):
    """Box plot of `column` for each season."""
    data = _with_month_and_season(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=data, x="season", y=column, order=SEASON_ORDER, hue="season",
                legend=False, ax=ax, palette="coolwarm")
    ax.set(title=f"{label_of(column)} by season", xlabel="Season", ylabel=label_of(column))
    return fig


def plot_correlation_heatmap(df, columns=None):
    """Heatmap of Pearson correlations between numeric columns."""
    if columns is None:
        columns = [c for c in LABELS if c in df.columns and df[c].notna().sum() > 30]
    corr = df[columns].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation heatmap (association, not causation)")
    return fig


def plot_scatter_trend(df, x_column, y_column="pm25", max_points=4000):
    """Scatter plot with a straight trend line."""
    data = df[[x_column, y_column]].dropna()
    if len(data) > max_points:
        data = data.sample(max_points, random_state=42)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.regplot(data=data, x=x_column, y=y_column, ax=ax, scatter_kws={"alpha": 0.25, "s": 12},
                line_kws={"color": "crimson"})
    ax.set(title=f"{label_of(y_column)} vs {label_of(x_column)}", xlabel=label_of(x_column), ylabel=label_of(y_column))
    return fig


def plot_actual_vs_predicted(test_predictions):
    """Scatter of actual vs predicted PM2.5 (points near the dashed line are accurate)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(test_predictions["actual"], test_predictions["predicted"], alpha=0.35, s=14)
    top = float(max(test_predictions["actual"].max(), test_predictions["predicted"].max()))
    ax.plot([0, top], [0, top], "r--", label="Perfect prediction")
    ax.set(title="Actual vs predicted next-day PM2.5 (test period)", xlabel="Actual", ylabel="Predicted")
    ax.legend()
    return fig


def plot_residuals(test_predictions):
    """Residual plot: residual = actual - predicted. Ideally centred on zero with no pattern."""
    residual = test_predictions["actual"] - test_predictions["predicted"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(test_predictions["predicted"], residual, alpha=0.35, s=14)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(title="Residuals (actual - predicted)", xlabel="Predicted PM2.5", ylabel="Residual")
    return fig


def plot_model_comparison(results_table):
    """Bar charts comparing MAE and RMSE (lower is better) and R2 (higher is better)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        sns.barplot(data=results_table, x="model", y=metric, hue="model", legend=False, ax=ax, palette="muted")
        ax.set_title(metric + (" (higher is better)" if metric == "R2" else " (lower is better)"))
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_feature_importance(importance_df, top_n=12):
    """Horizontal bar chart of the most important features."""
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"], color="teal")
    ax.set(title="Feature importance (best model)", xlabel="Importance")
    return fig


# ---------------------------------------------------------------------- Plotly

def px_timeseries(df, column, city, rolling_days=7):
    """Interactive daily line chart with a rolling average for one city."""
    data = df[df["city"] == city].sort_values("date").copy()
    data["rolling"] = data[column].rolling(rolling_days, min_periods=3).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["date"], y=data[column], mode="lines", name="Daily", opacity=0.45))
    fig.add_trace(go.Scatter(x=data["date"], y=data["rolling"], mode="lines", name=f"{rolling_days}-day average"))
    fig.update_layout(title=f"{label_of(column)} - {city}", xaxis_title="Date",
                      yaxis_title=label_of(column), hovermode="x unified", margin=dict(t=50, b=30))
    return fig


def px_monthly_bar(df, column, city=None):
    """Interactive bar chart of average value per calendar month."""
    data = df if city is None else df[df["city"] == city]
    monthly = data.assign(month=data["date"].dt.month).groupby("month")[column].mean().reindex(range(1, 13))
    fig = px.bar(x=MONTH_LABELS, y=monthly.values, labels={"x": "Month", "y": label_of(column)},
                 title=f"Average {label_of(column)} by month" + (f" - {city}" if city else ""))
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def px_pollutant_means(df, pollutants):
    """Bar chart of the average level of several pollutants (note: units differ)."""
    means = df[pollutants].mean()
    fig = px.bar(x=[p.upper() for p in means.index], y=means.values,
                 labels={"x": "Pollutant", "y": "Average value"}, title="Average pollutant levels (units differ)")
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def px_scatter_trend(df, x_column, y_column="pm25", max_points=3000):
    """Interactive scatter plot with a least-squares trend line."""
    data = df[[x_column, y_column, "city"]].dropna()
    if len(data) > max_points:
        data = data.sample(max_points, random_state=42)
    fig = px.scatter(data, x=x_column, y=y_column, color="city", opacity=0.5,
                     labels={x_column: label_of(x_column), y_column: label_of(y_column)},
                     title=f"{label_of(y_column)} vs {label_of(x_column)}")
    if len(data) > 2 and data[x_column].nunique() > 1:
        slope, intercept = np.polyfit(data[x_column], data[y_column], 1)
        xs = np.array([data[x_column].min(), data[x_column].max()])
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend line",
                                 line=dict(color="black", dash="dash")))
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def px_heatmap(df, columns):
    """Interactive correlation heatmap."""
    corr = df[columns].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Correlation heatmap (association, not causation)")
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def px_city_bar(df, column, cities=None):
    """Interactive bar chart of average `column` per city (sorted high to low)."""
    data = df if cities is None else df[df["city"].isin(cities)]
    means = data.groupby("city")[column].mean().sort_values(ascending=False)
    fig = px.bar(x=means.index, y=means.values, color=means.index,
                 labels={"x": "City", "y": label_of(column)}, title=f"Average {label_of(column)} by city")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def px_city_history(df, column, cities):
    """Interactive monthly-average line chart comparing several cities over time."""
    data = df[df["city"].isin(cities)].copy()
    data["month_start"] = data["date"].dt.to_period("M").dt.to_timestamp()
    monthly = data.groupby(["month_start", "city"])[column].mean().reset_index()
    fig = px.line(monthly, x="month_start", y=column, color="city",
                  labels={"month_start": "Month", column: label_of(column)},
                  title=f"Monthly average {label_of(column)}")
    fig.update_layout(hovermode="x unified", margin=dict(t=50, b=30))
    return fig


def px_actual_vs_predicted(test_predictions, city=None):
    """Line chart of actual vs predicted values over the test period."""
    data = test_predictions if city is None else test_predictions[test_predictions["city"] == city]
    data = data.sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["date"], y=data["actual"], mode="lines", name="Actual"))
    fig.add_trace(go.Scatter(x=data["date"], y=data["predicted"], mode="lines", name="Predicted"))
    fig.update_layout(title="Actual vs predicted next-day PM2.5 (test period)", xaxis_title="Date of last observation (estimate is for the next day)",
                      yaxis_title=label_of("pm25"), hovermode="x unified", margin=dict(t=50, b=30))
    return fig
