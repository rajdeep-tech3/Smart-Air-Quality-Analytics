"""Tests for feature engineering and chronological splitting (data-leakage checks)."""
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (TARGET_COLUMN, add_calendar_features, build_feature_table,
                                     get_season, get_training_rows)
from src.model_training import InsufficientDataError, chronological_split, train_and_compare


def _toy_data(days=60):
    return pd.DataFrame({
        "city": "Delhi", "date": pd.date_range("2023-01-01", periods=days),
        "pm25": np.arange(1.0, days + 1), "temperature": 20.0,
    })


def test_seasons():
    assert [get_season(m) for m in (1, 4, 7, 10)] == ["Winter", "Summer", "Monsoon", "Post-monsoon"]


def test_calendar_features():
    out = add_calendar_features(pd.DataFrame({"date": pd.to_datetime(["2023-08-15"])}))
    assert out.loc[0, ["year", "month", "day", "day_of_week"]].tolist() == [2023, 8, 15, 1]
    assert out.loc[0, "season"] == "Monsoon"


def test_lag_target_and_rolling_values_are_correct():
    table = build_feature_table(_toy_data()).set_index("date")
    row = table.loc["2023-01-20"]            # pm25 on that day = 20
    assert row["pm25_today"] == 20
    assert row["pm25_prev_day"] == 19
    assert row["pm25_roll7_mean"] == np.mean(range(14, 21))
    assert row["pm25_roll30_mean"] == np.mean(range(1, 21))
    assert row[TARGET_COLUMN] == 21           # tomorrow's value


def test_features_never_use_future_values():
    """Changing PM2.5 values AFTER day t must not change any feature of day t."""
    data = _toy_data()
    changed = data.copy()
    changed.loc[changed["date"] > "2023-01-30", "pm25"] = 9999.0
    before = build_feature_table(data).set_index("date")
    after = build_feature_table(changed).set_index("date")
    feature_cols = [c for c in before.columns if c not in (TARGET_COLUMN, "city", "season")]
    early = before.index <= "2023-01-30"
    pd.testing.assert_frame_equal(before.loc[early, feature_cols], after.loc[early, feature_cols])


def test_missing_days_do_not_create_false_lags():
    data = _toy_data().drop(index=[9])      # remove 2023-01-10
    table = build_feature_table(data).set_index("date")
    assert np.isnan(table.loc["2023-01-11", "pm25_prev_day"])
    assert np.isnan(table.loc["2023-01-09", TARGET_COLUMN])


def test_last_day_has_no_target_and_is_dropped_for_training():
    table = build_feature_table(_toy_data())
    assert np.isnan(table[TARGET_COLUMN].iloc[-1])
    assert len(get_training_rows(table)) == len(table) - 1


def test_chronological_split_has_no_overlap(cleaned_sample):
    rows = get_training_rows(build_feature_table(cleaned_sample))
    train, test, split_date = chronological_split(rows, 0.2)
    assert train["date"].max() < split_date <= test["date"].min()
    assert len(train) + len(test) == len(rows)


def test_insufficient_data_raises_instead_of_training():
    with pytest.raises(InsufficientDataError):
        train_and_compare(build_feature_table(_toy_data(40)))
