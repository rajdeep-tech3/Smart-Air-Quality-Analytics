"""Make next-day PM2.5 estimates with a saved model bundle.

The numbers produced here are statistical ESTIMATES learned from past data.
They are not official forecasts and must not be used for health decisions.
"""
import pandas as pd

from src.feature_engineering import build_feature_table

MIN_OBSERVATIONS = 30      # minimum PM2.5 observations a city needs
MAX_STALENESS_DAYS = 7     # warn when the newest observation is older than this (vs. data end)

DISCLAIMER = (
    "This is a machine-learning estimate based on historical patterns in the dataset. "
    "It is NOT an official air-quality forecast."
)


class InsufficientHistoryError(ValueError):
    """Raised when a city does not have enough history for a reliable estimate."""


def predict_next_day(bundle, cleaned_df, city):
    """Estimate PM2.5 for the day after the latest observation of `city`.

    Parameters
    ----------
    bundle : dict loaded with model_training.load_model_bundle()
    cleaned_df : cleaned data (output of data_cleaning.clean_dataset)
    city : city name exactly as it appears in cleaned_df

    Returns a dict with the prediction, the dates involved, the model name and
    a list of warnings. Raises InsufficientHistoryError when history is too short.
    """
    city_data = cleaned_df[cleaned_df["city"] == city]
    if city_data.empty:
        raise InsufficientHistoryError(f"No data found for city '{city}'.")
    observed = int(city_data["pm25"].notna().sum())
    if observed < MIN_OBSERVATIONS:
        raise InsufficientHistoryError(
            f"{city} has only {observed} PM2.5 observations; at least {MIN_OBSERVATIONS} are needed "
            "for the 7-day and 30-day averages to be meaningful. No estimate is shown."
        )

    table = build_feature_table(city_data)
    valid = table[table["pm25_today"].notna()]
    latest = valid.iloc[[-1]]  # most recent day with a real PM2.5 measurement
    base_date = pd.Timestamp(latest["date"].iloc[0])

    # Add any model feature that this dataset lacks (the pipeline will impute it).
    features = latest.copy()
    warnings = []
    for column in bundle["feature_columns"]:
        if column not in features.columns:
            features[column] = float("nan")
            warnings.append(f"Feature '{column}' is not in this dataset; it was filled by imputation.")
    if city not in bundle.get("cities", []):
        warnings.append(f"{city} was not in the model's training data, so the estimate is less reliable.")
    if (city_data["date"].max() - base_date).days > MAX_STALENESS_DAYS:
        warnings.append("The newest PM2.5 value is more than a week older than the end of the data.")
    if not bundle.get("beats_baseline", True):
        warnings.append("On the test period this model did not beat the simple 'tomorrow = today' baseline.")

    raw_prediction = float(bundle["pipeline"].predict(features[bundle["feature_columns"]])[0])
    return {
        "city": city,
        "prediction": max(raw_prediction, 0.0),
        "based_on_date": base_date,
        "forecast_date": base_date + pd.Timedelta(1, unit="D"),
        "latest_pm25": float(latest["pm25_today"].iloc[0]),
        "model_name": bundle["model_name"],
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
    }
