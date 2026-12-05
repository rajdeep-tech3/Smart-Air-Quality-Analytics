"""Create machine-learning features for next-day PM2.5 prediction.

How the table is organised
--------------------------
Each row represents one city on one day ``t`` ("today"). Everything in the row is
information that is already known at the end of day ``t``:

* ``pm25_today``        - PM2.5 measured on day t (the latest observation)
* ``pm25_prev_day``     - PM2.5 on day t-1
* ``pm25_roll7_mean``   - mean PM2.5 over days t-6 ... t
* ``pm25_roll30_mean``  - mean PM2.5 over days t-29 ... t
* weather of day t, and calendar information of day t

The TARGET is ``target_pm25_next_day`` = PM2.5 on day t+1. It is created with a
backward shift and is never used as an input. Because all lag / rolling values
look only at the past, no future information leaks into the features.
"""
import pandas as pd

from src.data_loader import WEATHER_COLUMNS

TARGET_COLUMN = "target_pm25_next_day"
CATEGORICAL_FEATURES = ["city", "season"]
CALENDAR_FEATURES = ["year", "month", "day", "day_of_week"]
PM25_HISTORY_FEATURES = ["pm25_today", "pm25_prev_day", "pm25_roll7_mean", "pm25_roll30_mean"]


def get_season(month):
    """Return the Indian meteorological season for a month number (1-12)."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"  # October and November


def add_calendar_features(df):
    """Add year, month, day, day_of_week and season columns based on 'date'."""
    df = df.copy()
    dates = pd.to_datetime(df["date"])
    df["year"] = dates.dt.year
    df["month"] = dates.dt.month
    df["day"] = dates.dt.day
    df["day_of_week"] = dates.dt.dayofweek  # Monday = 0
    df["season"] = df["month"].map(get_season)
    return df


def _features_for_one_city(city_df, city_name):
    """Build lag / rolling / target columns for a single city."""
    city_df = city_df.sort_values("date").drop_duplicates("date").set_index("date")
    # Put every calendar day in the table, so shift(1) really means "yesterday".
    full_index = pd.date_range(city_df.index.min(), city_df.index.max(), freq="D")
    city_df = city_df.reindex(full_index)

    pm25 = city_df["pm25"]
    out = pd.DataFrame(index=full_index)
    out["city"] = city_name
    out["pm25_today"] = pm25
    out["pm25_prev_day"] = pm25.shift(1)                              # yesterday
    out["pm25_roll7_mean"] = pm25.rolling(7, min_periods=3).mean()    # past 7 days incl. today
    out["pm25_roll30_mean"] = pm25.rolling(30, min_periods=10).mean() # past 30 days incl. today
    for column in WEATHER_COLUMNS:
        if column in city_df.columns:
            out[column] = city_df[column]
    out[TARGET_COLUMN] = pm25.shift(-1)                               # tomorrow (the label)
    out.index.name = "date"
    return out.reset_index()


def build_feature_table(df):
    """Build the full feature table (one row per city per calendar day).

    The last row of each city has no target (tomorrow is unknown) but is still
    kept, because it is the row used to predict the next day.
    """
    if "city" not in df.columns or "date" not in df.columns or "pm25" not in df.columns:
        raise ValueError("The data needs 'city', 'date' and 'pm25' columns to build features.")
    pieces = [_features_for_one_city(group, city) for city, group in df.groupby("city")]
    table = pd.concat(pieces, ignore_index=True)
    table = add_calendar_features(table)
    column_order = (
        ["city", "date"] + CALENDAR_FEATURES + ["season"] + PM25_HISTORY_FEATURES
        + [c for c in WEATHER_COLUMNS if c in table.columns] + [TARGET_COLUMN]
    )
    return table[column_order]


def get_feature_columns(table):
    """Return (numeric_feature_names, categorical_feature_names) present in the table."""
    numeric = CALENDAR_FEATURES + PM25_HISTORY_FEATURES + [
        c for c in WEATHER_COLUMNS if c in table.columns and table[c].notna().any()
    ]
    return numeric, list(CATEGORICAL_FEATURES)


def get_training_rows(table):
    """Keep only rows where both today's PM2.5 and tomorrow's target are known."""
    return table.dropna(subset=["pm25_today", TARGET_COLUMN]).reset_index(drop=True)
