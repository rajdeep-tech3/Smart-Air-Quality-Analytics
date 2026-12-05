"""Load air-quality CSV files and standardise their column names.

Public datasets name their columns differently ("PM2.5", "pm2_5", "Wind Speed",
"WS" ...). This module detects the columns it knows about, renames them to a
standard set and validates the result. It also contains a generator for a small
SYNTHETIC demo dataset that is used only as an offline fallback.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
SAMPLE_PATH = SAMPLE_DIR / "sample_air_quality_SYNTHETIC.csv"

SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA"

STANDARD_COLUMNS = [
    "city", "date", "pm25", "pm10", "no2", "so2", "co", "o3",
    "temperature", "humidity", "wind_speed", "rainfall", "aqi",
]
REQUIRED_COLUMNS = ["date", "pm25"]  # a missing city column is handled separately
POLLUTANT_COLUMNS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
WEATHER_COLUMNS = ["temperature", "humidity", "wind_speed", "rainfall"]

# Accepted spellings for each standard column. Names are compared after
# lower-casing and removing every character that is not a letter or digit,
# so "PM2.5", "pm2_5" and "PM 2.5" all become "pm25".
COLUMN_ALIASES = {
    "city": ["city", "cityname", "station", "location", "place"],
    "date": ["date", "datetime", "timestamp", "time", "day"],
    "pm25": ["pm25"],
    "pm10": ["pm10"],
    "no2": ["no2", "nitrogendioxide"],
    "so2": ["so2", "sulphurdioxide", "sulfurdioxide"],
    "co": ["co", "carbonmonoxide"],
    "o3": ["o3", "ozone"],
    "temperature": ["temperature", "temp", "tempc", "temperaturec", "airtemperature"],
    "humidity": ["humidity", "relativehumidity", "rh"],
    "wind_speed": ["windspeed", "wind", "windspeedkmh", "windspeedms", "ws"],
    "rainfall": ["rainfall", "rain", "precipitation", "precip", "prcp"],
    "aqi": ["aqi", "airqualityindex"],
}


class DataValidationError(ValueError):
    """Raised when a dataset cannot be used (for example, no PM2.5 column)."""


def _normalise_name(name):
    """Lower-case a column name and keep only letters and digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def detect_columns(df):
    """Map standard column names to the matching original column names.

    Returns a dict such as {"pm25": "PM2.5", "date": "Date"}. Columns that
    cannot be found are simply absent from the result.
    """
    original_by_normalised = {}
    for original in df.columns:
        original_by_normalised.setdefault(_normalise_name(original), original)

    mapping = {}
    for standard_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in original_by_normalised:
                mapping[standard_name] = original_by_normalised[alias]
                break
    return mapping


def standardise_columns(df):
    """Rename detected columns to standard names and drop unknown columns.

    A "data_source" column is kept if present, so synthetic data stays labelled.
    """
    mapping = detect_columns(df)
    rename_map = {original: standard for standard, original in mapping.items()}
    for original in df.columns:
        if _normalise_name(original) == "datasource":
            rename_map[original] = "data_source"
    renamed = df.rename(columns=rename_map)
    keep = [c for c in STANDARD_COLUMNS + ["data_source"] if c in renamed.columns]
    return renamed[keep].copy()


def validate_dataset(df):
    """Check that a standardised dataset is usable.

    Raises DataValidationError for fatal problems and returns a list of
    human-readable warnings for non-fatal ones.
    """
    if df.empty:
        raise DataValidationError("The dataset has no rows.")
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise DataValidationError(
            f"Required column(s) not found: {missing_required}. "
            "The file needs at least a date column and a PM2.5 column. "
            "Check the spelling of your column headers (e.g. 'Date', 'PM2.5')."
        )
    warnings = []
    if "city" not in df.columns:
        warnings.append("No city column found - all rows are treated as one city ('Unknown City').")
    for column in WEATHER_COLUMNS + ["pm10", "no2", "so2", "co", "o3", "aqi"]:
        if column not in df.columns:
            warnings.append(f"Optional column '{column}' not found - related features are disabled.")
    return warnings


def load_csv(path_or_buffer):
    """Read a CSV file and return (standardised DataFrame, report dict).

    The report contains the detected column mapping and validation warnings.
    Accepts a file path or any file-like object (for example a Streamlit upload).
    """
    if isinstance(path_or_buffer, (str, Path)):
        path = Path(path_or_buffer)
        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}. Put your CSV in data/raw/ or pass the correct path."
            )
    try:
        raw = pd.read_csv(path_or_buffer)
    except pd.errors.EmptyDataError as error:
        raise DataValidationError("The CSV file is empty.") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataValidationError(f"The file could not be read as a CSV: {error}") from error

    mapping = detect_columns(raw)
    df = standardise_columns(raw)
    warnings = validate_dataset(df)
    if "city" not in df.columns:
        df.insert(0, "city", "Unknown City")
    report = {"column_mapping": mapping, "warnings": warnings, "rows": len(df)}
    return df, report


# --------------------------------------------------------------------------
# Synthetic demo data (offline fallback only - NOT real measurements)
# --------------------------------------------------------------------------
# Rough, made-up profiles used only to create plausible-looking demo data.
_CITY_PROFILES = {
    "Delhi":     {"pm25": 95, "winter_effect": 0.70, "temp": 25, "temp_amp": 10, "humidity": 55},
    "Kolkata":   {"pm25": 65, "winter_effect": 0.55, "temp": 27, "temp_amp": 6,  "humidity": 70},
    "Mumbai":    {"pm25": 45, "winter_effect": 0.30, "temp": 28, "temp_amp": 3,  "humidity": 70},
    "Chennai":   {"pm25": 35, "winter_effect": 0.15, "temp": 29, "temp_amp": 3,  "humidity": 72},
    "Bengaluru": {"pm25": 30, "winter_effect": 0.20, "temp": 24, "temp_amp": 3,  "humidity": 65},
}


def generate_synthetic_sample(path=SAMPLE_PATH, seed=42, start="2021-01-01", end="2023-12-31"):
    """Create a small SYNTHETIC dataset (random numbers with seasonal patterns).

    The values are NOT real pollution measurements. A few missing values,
    duplicates, inconsistent city spellings and invalid readings are added on
    purpose so the cleaning code has something to demonstrate.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    day_of_year = dates.dayofyear.to_numpy()
    n_days = len(dates)
    frames = []

    for city, p in _CITY_PROFILES.items():
        temperature = p["temp"] + p["temp_amp"] * np.sin(2 * np.pi * (day_of_year - 59) / 365)
        temperature += rng.normal(0, 1.5, n_days)
        monsoon = np.exp(-(((day_of_year - 215) / 40.0) ** 2))  # peaks around early August
        winter = 0.5 * (1 + np.cos(2 * np.pi * (day_of_year - 15) / 365))  # peaks mid-January
        humidity = np.clip(p["humidity"] + 22 * monsoon + rng.normal(0, 6, n_days), 15, 100)
        rain_days = rng.random(n_days) < (0.05 + 0.6 * monsoon)
        rainfall = np.where(rain_days, rng.exponential(12, n_days), 0.0)
        wind_speed = np.clip(8 + 2 * monsoon + rng.normal(0, 2.5, n_days), 0.5, None)

        # Daily noise that carries over from one day to the next (autocorrelation)
        noise = np.zeros(n_days)
        for i in range(1, n_days):
            noise[i] = 0.8 * noise[i - 1] + rng.normal(0, 0.18)
        log_pm25 = (
            np.log(p["pm25"]) + p["winter_effect"] * (winter - 0.5) * 2
            - 0.5 * monsoon - 0.03 * (wind_speed - 8) - 0.01 * np.minimum(rainfall, 40) + noise
        )
        pm25 = np.clip(np.exp(log_pm25), 3, 700)
        pm10 = pm25 * rng.normal(1.8, 0.15, n_days)
        no2 = np.clip(18 + 0.15 * pm25 + rng.normal(0, 5, n_days), 1, None)
        so2 = np.clip(8 + rng.normal(0, 2.5, n_days), 0.5, None)
        co = np.clip(0.6 + 0.004 * pm25 + rng.normal(0, 0.15, n_days), 0.05, None)
        o3 = np.clip(30 + 1.2 * (temperature - p["temp"]) + rng.normal(0, 8, n_days), 2, None)

        frames.append(pd.DataFrame({
            "City": city, "Date": dates.strftime("%Y-%m-%d"),
            "PM2.5": pm25.round(1), "PM10": pm10.round(1), "NO2": no2.round(1),
            "SO2": so2.round(1), "CO": co.round(2), "O3": o3.round(1),
            "Temperature": temperature.round(1), "Humidity": humidity.round(0),
            "Wind Speed": wind_speed.round(1), "Rainfall": rainfall.round(1),
        }))

    data = pd.concat(frames, ignore_index=True)

    # Deliberate imperfections so the cleaning pipeline has work to do.
    for column in ["PM2.5", "PM10", "NO2", "Temperature", "Humidity", "Wind Speed"]:
        data.loc[rng.random(len(data)) < 0.02, column] = np.nan
    bad_rows = rng.choice(len(data), size=4, replace=False)
    data.loc[bad_rows[:2], "PM2.5"] = -999.0   # invalid sentinel value
    data.loc[bad_rows[2:], "Humidity"] = 150.0  # impossible humidity
    messy_names = {"Delhi": ["delhi ", "DELHI", "New Delhi"], "Bengaluru": ["Bangalore"]}
    for clean_name, variants in messy_names.items():
        rows = data.index[data["City"] == clean_name].to_numpy()
        for variant in variants:
            data.loc[rng.choice(rows, size=8, replace=False), "City"] = variant
    data = pd.concat([data, data.sample(10, random_state=seed)], ignore_index=True)  # duplicates
    data["Data_Source"] = SYNTHETIC_LABEL

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def load_sample_data():
    """Load the bundled synthetic demo dataset (created on first use if missing)."""
    if not SAMPLE_PATH.exists():
        generate_synthetic_sample(SAMPLE_PATH)
    return load_csv(SAMPLE_PATH)


def is_synthetic(df):
    """Return True if the dataset is labelled as synthetic demo data."""
    if "data_source" not in df.columns:
        return False
    return bool(df["data_source"].astype(str).str.contains("SYNTHETIC", case=False).any())
