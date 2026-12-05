"""Answer the eight EDA questions directly from the data (no hard-coded results)."""
import pandas as pd

from src.data_loader import POLLUTANT_COLUMNS
from src.feature_engineering import get_season

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CAUSATION_NOTE = "Correlation describes how two variables move together; it does not prove that one causes the other."


def describe_correlation(r):
    """Turn a correlation coefficient into plain words (strength + direction)."""
    if pd.isna(r):
        return "could not be computed"
    size = abs(r)
    if size < 0.2:
        strength = "very weak"
    elif size < 0.4:
        strength = "weak"
    elif size < 0.6:
        strength = "moderate"
    elif size < 0.8:
        strength = "strong"
    else:
        strength = "very strong"
    direction = "positive" if r > 0 else "negative"
    return f"{strength} {direction}"


def _city_mean_answer(df, column, label):
    if column not in df.columns or df[column].notna().sum() == 0:
        return f"No {label} data available."
    means = df.groupby("city")[column].mean().sort_values(ascending=False)
    return f"{means.index[0]} has the highest average {label} ({means.iloc[0]:.1f}); {means.index[-1]} has the lowest ({means.iloc[-1]:.1f})."


def _weather_answer(df, column, label):
    if column not in df.columns or df[column].notna().sum() == 0:
        return f"No {label} data available."
    pair = df[["pm25", column]].dropna()
    if len(pair) < 30:
        return f"Too few rows with both PM2.5 and {label} to measure a relationship."
    pearson = pair["pm25"].corr(pair[column])
    spearman = pair["pm25"].corr(pair[column], method="spearman")
    return (f"Pearson r = {pearson:.2f} ({describe_correlation(pearson)}); "
            f"Spearman rho = {spearman:.2f}. This is an association only. {CAUSATION_NOTE}")


def answer_eda_questions(df):
    """Return a list of {"question", "answer"} dictionaries for the 8 EDA questions."""
    answers = []
    data = df.copy()
    data["month"] = data["date"].dt.month
    data["season"] = data["month"].map(get_season)

    answers.append({"question": "1. Which city has the highest average PM2.5?",
                    "answer": _city_mean_answer(data, "pm25", "PM2.5")})
    answers.append({"question": "2. Which city has the highest average PM10?",
                    "answer": _city_mean_answer(data, "pm10", "PM10")})

    monthly = data.groupby("month")["pm25"].mean().dropna()
    if monthly.empty:
        monthly_text = "No PM2.5 data available."
    else:
        monthly_text = (f"Across all cities the highest monthly average PM2.5 is in {MONTH_NAMES[monthly.idxmax() - 1]} "
                        f"({monthly.max():.1f}) and the lowest in {MONTH_NAMES[monthly.idxmin() - 1]} ({monthly.min():.1f}).")
    answers.append({"question": "3. What are the monthly pollution patterns?", "answer": monthly_text})

    seasonal = data.groupby("season")["pm25"].mean().dropna().sort_values(ascending=False)
    seasonal_text = "No PM2.5 data available." if seasonal.empty else (
        "Average PM2.5 by season: " + ", ".join(f"{s} {v:.1f}" for s, v in seasonal.items()) + ".")
    answers.append({"question": "4. How does pollution change between seasons?", "answer": seasonal_text})

    answers.append({"question": "5. Is temperature related to PM2.5?", "answer": _weather_answer(data, "temperature", "temperature")})
    answers.append({"question": "6. How does humidity relate to pollution?", "answer": _weather_answer(data, "humidity", "humidity")})
    answers.append({"question": "7. What is the relationship between wind speed and PM2.5?",
                    "answer": _weather_answer(data, "wind_speed", "wind speed")})

    pollutants = [c for c in POLLUTANT_COLUMNS if c in data.columns and data[c].notna().sum() > 30]
    if len(pollutants) >= 2:
        corr = data[pollutants].corr()
        pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(pollutants) for b in pollutants[i + 1:]]
        pairs = sorted(pairs, key=lambda item: abs(item[2]), reverse=True)[:3]
        text = "; ".join(f"{a.upper()} & {b.upper()}: r = {r:.2f}" for a, b, r in pairs)
        text = f"Strongest pairwise correlations: {text}. {CAUSATION_NOTE}"
    else:
        text = "Not enough pollutant columns to compare."
    answers.append({"question": "8. Which pollutants show the strongest correlations?", "answer": text})
    return answers
