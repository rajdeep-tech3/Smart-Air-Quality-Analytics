"""Tests for data loading and cleaning."""
import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import (clean_city_names, clean_dataset, flag_outliers,
                               mark_invalid_values, merge_weather_air)
from src.data_loader import DataValidationError, detect_columns, load_csv, load_sample_data


def test_column_detection_handles_different_spellings():
    df = pd.DataFrame(columns=["Station", "Date", "PM2.5", "pm_10", "Wind Speed", "Temp", "RH"])
    mapping = detect_columns(df)
    assert mapping["city"] == "Station"
    assert mapping["pm25"] == "PM2.5" and mapping["pm10"] == "pm_10"
    assert mapping["wind_speed"] == "Wind Speed" and mapping["temperature"] == "Temp"
    assert mapping["humidity"] == "RH"


def test_missing_required_column_gives_clear_error(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"City": ["Delhi"], "Date": ["2023-01-01"], "NO2": [10]}).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="PM2.5"):
        load_csv(path)


def test_missing_file_gives_clear_error():
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_csv("does_not_exist.csv")


def test_dataset_without_city_column_is_accepted(tmp_path):
    path = tmp_path / "one_city.csv"
    pd.DataFrame({"Date": ["2023-01-01", "2023-01-02"], "PM2.5": [50, 60]}).to_csv(path, index=False)
    df, report = load_csv(path)
    assert (df["city"] == "Unknown City").all()
    assert any("No city column" in w for w in report["warnings"])


def test_city_names_are_standardised():
    cleaned = clean_city_names(pd.Series(["delhi ", "DELHI", "New Delhi", "Bangalore", "mumbai"]))
    assert list(cleaned) == ["Delhi", "Delhi", "Delhi", "Bengaluru", "Mumbai"]


def test_invalid_values_become_missing():
    df = pd.DataFrame({"pm25": [10.0, -5.0, 3000.0], "humidity": [50.0, 150.0, 40.0]})
    cleaned, counts = mark_invalid_values(df)
    assert cleaned["pm25"].isna().tolist() == [False, True, True]
    assert cleaned["humidity"].isna().tolist() == [False, True, False]
    assert counts == {"pm25": 2, "humidity": 1}


def test_outliers_are_flagged_but_not_removed():
    values = [50.0] * 30 + [52.0] * 30 + [500.0]
    df = pd.DataFrame({"city": "Delhi", "pm25": values})
    flagged = flag_outliers(df, columns=("pm25",))
    assert len(flagged) == len(df)
    assert flagged["pm25_outlier"].sum() == 1


def test_clean_dataset_removes_duplicates_and_converts_dates():
    raw = pd.DataFrame({
        "city": ["delhi", "Delhi ", "Delhi"],
        "date": ["2023-01-01", "2023-01-01", "2023-01-02"],
        "pm25": [100.0, 100.0, 120.0],
    })
    cleaned, report = clean_dataset(raw)
    assert len(cleaned) == 2
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])
    assert report["exact_duplicates_removed"] == 1


def test_short_gaps_filled_forward_only():
    raw = pd.DataFrame({
        "city": "Delhi", "date": pd.date_range("2023-01-01", periods=5),
        "pm25": [10.0, np.nan, 12.0, 13.0, 14.0],
        "temperature": [np.nan, 20.0, np.nan, np.nan, 23.0],
    })
    cleaned, _ = clean_dataset(raw)
    assert np.isnan(cleaned.loc[1, "pm25"])                 # target is never filled
    assert np.isnan(cleaned.loc[0, "temperature"])          # nothing earlier to carry forward
    assert cleaned.loc[2, "temperature"] == 20.0            # carried forward from the past


def test_merge_weather_air():
    air = pd.DataFrame({"city": ["Delhi"] * 2, "date": ["2023-01-01", "2023-01-02"], "pm25": [90.0, 95.0]})
    weather = pd.DataFrame({"city": ["delhi"] * 2, "date": ["2023-01-01", "2023-01-02"],
                            "temperature": [10.0, 11.0], "humidity": [60.0, 65.0]})
    merged = merge_weather_air(air, weather)
    assert merged["temperature"].tolist() == [10.0, 11.0]
    with pytest.raises(DataValidationError):
        merge_weather_air(air, weather.assign(city="Mumbai"))


def test_bundled_sample_loads_and_cleans():
    raw, report = load_sample_data()
    cleaned, _ = clean_dataset(raw)
    assert {"city", "date", "pm25"} <= set(cleaned.columns)
    assert cleaned["city"].nunique() == 5
    assert raw["data_source"].str.contains("SYNTHETIC").all()
