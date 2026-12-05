"""Smart Air Quality & Pollution Analytics System - Streamlit dashboard.

Run with:  streamlit run app.py
"""
import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import visualization as viz  # noqa: E402
from src.data_cleaning import available_columns, clean_dataset, data_quality_report  # noqa: E402
from src.data_loader import (PROCESSED_DIR, POLLUTANT_COLUMNS, SYNTHETIC_LABEL,  # noqa: E402
                             DataValidationError, is_synthetic, load_csv, load_sample_data)
from src.feature_engineering import build_feature_table  # noqa: E402
from src.model_training import (MODEL_PATH, InsufficientDataError, load_model_bundle,  # noqa: E402
                                save_model_bundle, train_and_compare)
from src.prediction import DISCLAIMER, InsufficientHistoryError, predict_next_day  # noqa: E402

PROCESSED_FILE = PROCESSED_DIR / "cleaned_air_quality.csv"
SOURCE_DEMO = "Bundled demo dataset (synthetic)"
SOURCE_PROCESSED = "Processed dataset (data/processed)"
SOURCE_UPLOAD = "Upload my own CSV"
PAGES = ["Overview", "City Analysis", "Weather Analysis", "City Comparison", "ML Prediction", "Data Explorer"]
WHO_PM25_24H = 15   # WHO 2021 24-hour air-quality guideline for PM2.5 (µg/m³)
NAAQS_PM25_24H = 60  # India NAAQS 24-hour standard for PM2.5 (µg/m³)

st.set_page_config(page_title="Smart Air Quality Analytics", page_icon="🌫️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 1300px;}
    div[data-testid="stMetric"] {
        background: rgba(120, 130, 160, 0.10); border: 1px solid rgba(120, 130, 160, 0.25);
        border-radius: 12px; padding: 14px 16px;
    }
    h1, h2, h3 {font-family: "Segoe UI", Roboto, sans-serif;}
    .app-subtitle {color: #6b7280; margin-top: -0.6rem; margin-bottom: 1rem;}
    .note-box {background: rgba(250, 190, 60, 0.15); border-left: 4px solid #f0a500;
               padding: 0.6rem 0.9rem; border-radius: 6px; margin-bottom: 0.8rem;}
    @media (max-width: 700px) {.block-container {padding-left: 0.8rem; padding-right: 0.8rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner="Preparing data...")
def load_demo_data():
    """Clean the bundled synthetic dataset."""
    raw, _ = load_sample_data()
    cleaned, _ = clean_dataset(raw)
    return cleaned


@st.cache_data(show_spinner="Loading processed data...")
def load_processed_data():
    """Read data/processed/cleaned_air_quality.csv (created by run_pipeline.py)."""
    df = pd.read_csv(PROCESSED_FILE, parse_dates=["date"])
    return df


@st.cache_data(show_spinner="Cleaning uploaded file...")
def load_uploaded_data(file_bytes):
    """Load and clean a user-uploaded CSV."""
    raw, report = load_csv(io.BytesIO(file_bytes))
    cleaned, _ = clean_dataset(raw)
    return cleaned, report["warnings"]


def choose_data():
    """Sidebar controls that pick the dataset. Returns (DataFrame or None, message list)."""
    options = [SOURCE_DEMO] + ([SOURCE_PROCESSED] if PROCESSED_FILE.exists() else []) + [SOURCE_UPLOAD]
    source = st.sidebar.selectbox("Data source", options)
    messages = []
    try:
        if source == SOURCE_DEMO:
            return load_demo_data(), messages
        if source == SOURCE_PROCESSED:
            return load_processed_data(), messages
        uploaded = st.sidebar.file_uploader("CSV with date, PM2.5 and (ideally) city columns", type="csv")
        if uploaded is None:
            st.info("Upload a CSV in the sidebar, or switch to the bundled demo dataset.")
            return None, messages
        df, messages = load_uploaded_data(uploaded.getvalue())
        return df, messages
    except (DataValidationError, FileNotFoundError, ValueError) as error:
        st.error(f"Could not load the data: {error}")
        return None, messages


def page_header(title, subtitle):
    st.title(title)
    st.markdown(f'<div class="app-subtitle">{subtitle}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------ pages
def page_overview(df):
    page_header("Smart Air Quality & Pollution Analytics System",
                "Explore air pollution and weather patterns, and estimate next-day PM2.5 with machine learning.")
    st.write(
        "This dashboard analyses daily air-quality and weather records across Indian cities. "
        "Use the sidebar to open the city analysis, weather relationships, city comparison, "
        "machine-learning estimate and the raw data explorer."
    )
    pm10_mean = df["pm10"].mean() if "pm10" in df.columns else float("nan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cities", df["city"].nunique())
    c2.metric("Observations", f"{len(df):,}")
    c3.metric("Average PM2.5 (µg/m³)", f"{df['pm25'].mean():.1f}")
    c4.metric("Average PM10 (µg/m³)", "n/a" if pd.isna(pm10_mean) else f"{pm10_mean:.1f}")

    st.subheader("Pollution summary")
    valid = df["pm25"].dropna()
    s1, s2 = st.columns(2)
    s1.metric(f"Days above India's 24-h PM2.5 standard ({NAAQS_PM25_24H} µg/m³)", f"{(valid > NAAQS_PM25_24H).mean():.0%}")
    s2.metric(f"Days above WHO 2021 24-h guideline ({WHO_PM25_24H} µg/m³)", f"{(valid > WHO_PM25_24H).mean():.0%}")
    st.plotly_chart(viz.px_city_bar(df, "pm25"), width="stretch")

    st.subheader("Dataset information")
    st.write(f"**Period:** {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    pollutants = available_columns(df, POLLUTANT_COLUMNS)
    st.write(df[pollutants].describe().T.round(2))
    st.caption("PM2.5 and PM10 are in µg/m³. Units of other pollutants depend on the original dataset.")


def page_city_analysis(df):
    page_header("City Analysis", "Pollution trends for a single city.")
    city = st.selectbox("Select a city", sorted(df["city"].unique()))
    city_df = df[df["city"] == city]
    st.plotly_chart(viz.px_timeseries(df, "pm25", city), width="stretch")
    if "pm10" in df.columns and city_df["pm10"].notna().any():
        st.plotly_chart(viz.px_timeseries(df, "pm10", city), width="stretch")
    left, right = st.columns(2)
    pollutants = available_columns(city_df, POLLUTANT_COLUMNS)
    left.plotly_chart(viz.px_pollutant_means(city_df, pollutants), width="stretch")
    right.plotly_chart(viz.px_monthly_bar(df, "pm25", city), width="stretch")


def page_weather(df):
    page_header("Weather Analysis", "How PM2.5 moves together with weather. Association is not causation.")
    weather = available_columns(df, ["temperature", "humidity", "wind_speed"])
    if not weather:
        st.warning("This dataset has no temperature, humidity or wind speed columns.")
        return
    choice = st.selectbox("City filter", ["All cities"] + sorted(df["city"].unique()))
    data = df if choice == "All cities" else df[df["city"] == choice]
    columns = st.columns(len(weather))
    for column, name in zip(columns, weather):
        pair = data[["pm25", name]].dropna()
        r = pair["pm25"].corr(pair[name]) if len(pair) > 2 else float("nan")
        column.metric(f"r: PM2.5 vs {viz.label_of(name).split(' (')[0].lower()}", "n/a" if pd.isna(r) else f"{r:.2f}")
    for name in weather:
        st.plotly_chart(viz.px_scatter_trend(data, name), width="stretch")
    heat_columns = available_columns(data, POLLUTANT_COLUMNS + ["temperature", "humidity", "wind_speed", "rainfall"])
    st.plotly_chart(viz.px_heatmap(data, heat_columns), width="stretch")
    st.caption("Correlation coefficients (r) range from -1 to +1. They describe association only; "
               "other factors (season, emissions, geography) influence both weather and pollution.")


def page_comparison(df):
    page_header("City Comparison", "Compare average pollution and history across cities.")
    cities = sorted(df["city"].unique())
    selected = st.multiselect("Cities to compare", cities, default=cities[:min(4, len(cities))])
    pollutant = st.selectbox("Pollutant", available_columns(df, POLLUTANT_COLUMNS))
    if not selected:
        st.info("Select at least one city.")
        return
    st.plotly_chart(viz.px_city_bar(df, pollutant, selected), width="stretch")
    ranking = (df[df["city"].isin(selected)].groupby("city")[pollutant]
               .agg(["mean", "median", "max"]).sort_values("mean", ascending=False).round(1))
    ranking.insert(0, "rank (1 = most polluted)", range(1, len(ranking) + 1))
    st.subheader("Pollution ranking")
    st.dataframe(ranking, width="stretch")
    st.plotly_chart(viz.px_city_history(df, pollutant, selected), width="stretch")


def train_model_now(df):
    """Train on the currently loaded data and save the model (used by the dashboard button)."""
    table = build_feature_table(df)
    outcome = train_and_compare(table)
    label = "synthetic" if is_synthetic(df) else "dashboard data"
    save_model_bundle(outcome, data_label=label)


def page_prediction(df):
    page_header("ML Prediction", "Estimate the next day's PM2.5 for a city.")
    st.markdown(f'<div class="note-box"><b>Important:</b> {DISCLAIMER}</div>', unsafe_allow_html=True)

    with st.expander("Train or retrain the model on the data currently loaded"):
        st.write("Trains Linear Regression, Random Forest and Gradient Boosting with a chronological split.")
        if st.button("Train model now"):
            try:
                with st.spinner("Training models..."):
                    train_model_now(df)
                st.success("Model trained and saved. Reloading...")
                st.rerun()
            except InsufficientDataError as error:
                st.warning(f"Training was skipped: {error}")

    try:
        bundle = load_model_bundle(MODEL_PATH)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    except Exception as error:  # e.g. model saved with a different scikit-learn version
        st.error(f"The saved model could not be loaded ({error}). Retrain it with the button above.")
        return

    city = st.selectbox("Select a city", sorted(df["city"].unique()))
    try:
        result = predict_next_day(bundle, df, city)
    except InsufficientHistoryError as error:
        st.warning(str(error))
        return

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Estimated PM2.5 for {result['forecast_date']:%d %b %Y}", f"{result['prediction']:.1f} µg/m³")
    c2.metric(f"Latest observed ({result['based_on_date']:%d %b %Y})", f"{result['latest_pm25']:.1f} µg/m³")
    c3.metric("Model used", result["model_name"])
    for warning in result["warnings"]:
        st.warning(warning)
    if bundle.get("data_label") == "synthetic":
        st.warning(f"The saved model was trained on {SYNTHETIC_LABEL}. Its numbers say nothing about real air quality.")

    st.subheader("Evaluation on the test period")
    st.caption(f"Trained on dates before {bundle['split_date']:%d %b %Y} ({bundle['n_train']:,} rows); "
               f"tested on later dates ({bundle['n_test']:,} rows).")
    st.dataframe(bundle["results_table"].round(3), width="stretch", hide_index=True)
    with st.expander("What do MAE, RMSE and R² mean?"):
        st.markdown(
            "- **MAE** - average size of the error in µg/m³ (lower is better).\n"
            "- **RMSE** - like MAE but punishes big misses more (lower is better).\n"
            "- **R²** - share of the variation explained; 1 is perfect, 0 is no better than the average.\n"
            "- **Persistence baseline** - simply predicts 'tomorrow = today'. A useful model should beat it."
        )
    predictions = bundle["test_predictions"]
    scope = st.radio("Show chart for", ["Selected city", "All cities"], horizontal=True)
    st.plotly_chart(viz.px_actual_vs_predicted(predictions, city if scope == "Selected city" else None),
                    width="stretch")


def page_explorer(df):
    page_header("Data Explorer", "Search, filter, inspect and download the processed data.")
    left, mid, right = st.columns(3)
    cities = left.multiselect("Cities", sorted(df["city"].unique()))
    search = mid.text_input("Search city name")
    low, high = float(df["pm25"].min()), float(df["pm25"].max())
    pm_range = right.slider("PM2.5 range", low, high, (low, high))
    dates = st.date_input("Date range", (df["date"].min().date(), df["date"].max().date()))

    view = df
    if cities:
        view = view[view["city"].isin(cities)]
    if search:
        view = view[view["city"].str.contains(search, case=False, na=False)]
    view = view[view["pm25"].isna() | view["pm25"].between(*pm_range)]
    if isinstance(dates, tuple) and len(dates) == 2:
        view = view[(view["date"] >= pd.Timestamp(dates[0])) & (view["date"] <= pd.Timestamp(dates[1]))]

    st.write(f"Showing **{len(view):,}** of {len(df):,} rows")
    st.dataframe(view, width="stretch", height=380)
    st.download_button("Download filtered data as CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="air_quality_filtered.csv", mime="text/csv")

    st.subheader("Data quality")
    st.dataframe(data_quality_report(df), width="stretch", hide_index=True)
    flags = [c for c in df.columns if c.endswith("_outlier")]
    if flags:
        st.caption("Outlier flags (kept in the data, not deleted): "
                   + ", ".join(f"{c.replace('_outlier', '')}: {int(df[c].sum())}" for c in flags))


# ------------------------------------------------------------------------- main
def main():
    st.sidebar.title("🌫️ Air Quality Analytics")
    page = st.sidebar.radio("Navigation", PAGES)
    df, messages = choose_data()
    if df is None:
        return
    for message in messages:
        st.sidebar.caption(f"ℹ️ {message}")
    if is_synthetic(df):
        st.warning(f"**{SYNTHETIC_LABEL}** - the numbers in this dashboard are random demo values, "
                   "not real pollution measurements.")
    {
        "Overview": page_overview, "City Analysis": page_city_analysis,
        "Weather Analysis": page_weather, "City Comparison": page_comparison,
        "ML Prediction": page_prediction, "Data Explorer": page_explorer,
    }[page](df)


main()
