"""Reusable data-cleaning functions for air-quality data.

Cleaning philosophy used here:
* Impossible values (negative PM2.5, humidity above 100 %) are set to missing.
* Extreme but possible values are only FLAGGED as outliers, never deleted,
  because severe pollution episodes are real events.
* Missing values are filled only by carrying the last known value FORWARD for a
  few days (never backwards), so no future information leaks into the past.
  PM2.5 itself (the prediction target) is never filled in.
"""
import pandas as pd

from src.data_loader import PROCESSED_DIR, POLLUTANT_COLUMNS, WEATHER_COLUMNS, DataValidationError

# Known alternative spellings of Indian city names -> one standard name.
CITY_NAME_FIXES = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "calcutta": "Kolkata", "madras": "Chennai",
    "new delhi": "Delhi", "gurgaon": "Gurugram", "trivandrum": "Thiruvananthapuram",
}

# Physically plausible ranges. Values outside are treated as invalid (-> NaN).
# Units differ between datasets (especially CO), so ranges are deliberately wide.
VALID_RANGES = {
    "pm25": (0, 2000), "pm10": (0, 3000), "no2": (0, 1000), "so2": (0, 1000),
    "co": (0, 200), "o3": (0, 1000), "aqi": (0, 1000),
    "temperature": (-50, 60), "humidity": (0, 100), "wind_speed": (0, 400), "rainfall": (0, 2000),
}

NUMERIC_COLUMNS = list(VALID_RANGES.keys())
FILL_LIMIT_DAYS = 3  # how many consecutive missing rows may be filled from the last known value


def clean_city_names(series):
    """Strip spaces, fix capitalisation and map known alternative spellings."""
    cleaned = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    lowered = cleaned.str.lower()
    fixed = lowered.map(CITY_NAME_FIXES)
    title_case = cleaned.str.title()
    return fixed.fillna(title_case)


def convert_dates(df):
    """Convert the date column to datetime (whole days) and drop unreadable dates.

    Returns (dataframe, number_of_rows_dropped).
    """
    df = df.copy()
    parsed = pd.to_datetime(df["date"], errors="coerce")
    if parsed.isna().mean() > 0.5:  # many Indian files use day-first dates like 31-01-2023
        parsed = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    df["date"] = parsed.dt.normalize()
    before = len(df)
    df = df.dropna(subset=["date"])
    return df, before - len(df)


def coerce_numeric_columns(df):
    """Make sure measurement columns are numeric (text such as 'NA' becomes NaN)."""
    df = df.copy()
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def mark_invalid_values(df):
    """Set impossible values to NaN. Returns (dataframe, {column: count})."""
    df = df.copy()
    invalid_counts = {}
    for column, (low, high) in VALID_RANGES.items():
        if column in df.columns:
            invalid = (df[column] < low) | (df[column] > high)
            if invalid.sum() > 0:
                invalid_counts[column] = int(invalid.sum())
                df.loc[invalid, column] = float("nan")
    return df, invalid_counts


def flag_outliers(df, columns=("pm25", "pm10"), factor=3.0):
    """Add a boolean '<column>_outlier' flag using a per-city IQR rule.

    A value is flagged when it lies more than `factor` x IQR above Q3 or below Q1
    for its city. Rows are NEVER removed: high values may be real pollution events.
    """
    df = df.copy()
    for column in columns:
        if column not in df.columns:
            continue
        grouped = df.groupby("city")[column]
        q1 = grouped.transform(lambda s: s.quantile(0.25))
        q3 = grouped.transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        df[f"{column}_outlier"] = (df[column] > q3 + factor * iqr) | (df[column] < q1 - factor * iqr)
    return df


def aggregate_daily(df):
    """Combine rows of the same city and day (e.g. hourly data) into daily means."""
    numeric = [c for c in df.columns if c in NUMERIC_COLUMNS]
    extra = [c for c in df.columns if c not in numeric + ["city", "date"]]
    aggregations = {c: "mean" for c in numeric}
    aggregations.update({c: "first" for c in extra})
    return df.groupby(["city", "date"], as_index=False).agg(aggregations)


def fill_short_gaps(df, limit=FILL_LIMIT_DAYS):
    """Forward-fill short gaps in supporting columns, per city (past values only).

    PM2.5 is left untouched because it is the prediction target.
    """
    df = df.sort_values(["city", "date"]).copy()
    fill_columns = [c for c in NUMERIC_COLUMNS if c in df.columns and c != "pm25"]
    for column in fill_columns:
        df[column] = df.groupby("city")[column].ffill(limit=limit)
    return df


def merge_weather_air(air_df, weather_df):
    """Merge a weather dataset into an air-quality dataset on city and date.

    Both inputs must already use standard column names. Weather values only fill
    columns that are missing or empty in the air-quality data.
    """
    air, weather = air_df.copy(), weather_df.copy()
    for frame in (air, weather):
        frame["city"] = clean_city_names(frame["city"])
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    weather_cols = [c for c in WEATHER_COLUMNS if c in weather.columns]
    if not weather_cols:
        raise DataValidationError("The weather dataset has none of: " + ", ".join(WEATHER_COLUMNS))
    weather = weather[["city", "date"] + weather_cols].drop_duplicates(["city", "date"])
    merged = air.merge(weather, on=["city", "date"], how="left", suffixes=("", "_weather"))
    overlap = air[["city", "date"]].merge(weather[["city", "date"]], on=["city", "date"])
    if overlap.empty:
        raise DataValidationError(
            "The two datasets share no (city, date) pairs - check city names and date formats."
        )
    for column in weather_cols:
        extra = f"{column}_weather"
        if extra in merged.columns:
            merged[column] = merged[column].combine_first(merged[extra])
            merged = merged.drop(columns=extra)
    return merged


def clean_dataset(df):
    """Run the complete cleaning pipeline on a standardised DataFrame.

    Returns (cleaned DataFrame, report dict describing what was changed).
    """
    if df.empty:
        raise DataValidationError("Cannot clean an empty dataset.")
    report = {"rows_in": len(df)}
    df = df.copy()
    if "city" not in df.columns:
        df["city"] = "Unknown City"
    df["city"] = clean_city_names(df["city"])

    df, dropped_dates = convert_dates(df)
    report["rows_dropped_bad_date"] = dropped_dates
    df = coerce_numeric_columns(df)

    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = before - len(df)

    df, report["invalid_values_set_to_missing"] = mark_invalid_values(df)

    before = len(df)
    df = aggregate_daily(df)
    report["rows_merged_same_city_day"] = before - len(df)

    df = fill_short_gaps(df)
    df = flag_outliers(df)
    df = df.sort_values(["city", "date"]).reset_index(drop=True)

    if df["pm25"].notna().sum() == 0:
        raise DataValidationError("No valid PM2.5 values remain after cleaning.")
    report["rows_out"] = len(df)
    report["missing_values_after_cleaning"] = {
        c: int(n) for c, n in df.isna().sum().items() if n > 0
    }
    report["outliers_flagged"] = {
        c: int(df[c].sum()) for c in df.columns if c.endswith("_outlier")
    }
    return df, report


def data_quality_report(df):
    """Return a per-column summary table (type, missing values, min, max)."""
    rows = []
    for column in df.columns:
        series = df[column]
        is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        rows.append({
            "column": column,
            "type": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_%": round(100 * series.isna().mean(), 2),
            "min": series.min() if is_numeric else None,
            "max": series.max() if is_numeric else None,
        })
    return pd.DataFrame(rows)


def save_processed(df, filename="cleaned_air_quality.csv", folder=PROCESSED_DIR):
    """Save a cleaned DataFrame to data/processed/ and return the file path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    df.to_csv(path, index=False)
    return path


def available_columns(df, candidates):
    """Return the candidate column names that exist and contain data."""
    return [c for c in candidates if c in df.columns and df[c].notna().any()]


__all__ = [
    "clean_city_names", "convert_dates", "coerce_numeric_columns", "mark_invalid_values",
    "flag_outliers", "aggregate_daily", "fill_short_gaps", "merge_weather_air",
    "clean_dataset", "data_quality_report", "save_processed", "available_columns",
    "POLLUTANT_COLUMNS", "WEATHER_COLUMNS",
]
