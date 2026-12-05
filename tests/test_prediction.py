"""Tests for model saving, loading and the prediction pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import build_feature_table
from src.model_training import (load_model_bundle, save_model_bundle, train_and_compare)
from src.prediction import InsufficientHistoryError, predict_next_day


@pytest.fixture(scope="module")
def trained(cleaned_sample, tmp_path_factory):
    outcome = train_and_compare(build_feature_table(cleaned_sample), seed=42)
    path = save_model_bundle(outcome, tmp_path_factory.mktemp("models") / "model.joblib", "synthetic")
    return outcome, path


def test_all_models_have_metrics(trained):
    table = trained[0]["results_table"]
    assert set(table["model"]) == {"Persistence baseline", "Linear Regression", "Random Forest", "Gradient Boosting"}
    assert table[["MAE", "RMSE", "R2"]].notna().all().all()


def test_training_is_reproducible(cleaned_sample, trained):
    again = train_and_compare(build_feature_table(cleaned_sample), seed=42)
    pd.testing.assert_frame_equal(trained[0]["results_table"], again["results_table"])


def test_saved_model_loads_and_predicts_same_as_original(trained, cleaned_sample):
    outcome, path = trained
    bundle = load_model_bundle(path)
    assert bundle["model_name"] == outcome["best_model_name"]
    sample = build_feature_table(cleaned_sample).dropna().tail(20)
    expected = outcome["pipelines"][bundle["model_name"]].predict(sample[bundle["feature_columns"]])
    np.testing.assert_allclose(bundle["pipeline"].predict(sample[bundle["feature_columns"]]), expected)


def test_predict_next_day_returns_sensible_result(trained, cleaned_sample):
    bundle = load_model_bundle(trained[1])
    result = predict_next_day(bundle, cleaned_sample, "Delhi")
    last_date = cleaned_sample.loc[cleaned_sample["city"] == "Delhi", "date"].max()
    assert result["prediction"] >= 0
    assert result["forecast_date"] > result["based_on_date"]
    assert result["based_on_date"] <= last_date
    assert "NOT an official" in result["disclaimer"]


def test_prediction_refuses_when_history_is_too_short(trained, cleaned_sample):
    bundle = load_model_bundle(trained[1])
    short = cleaned_sample[cleaned_sample["city"] == "Delhi"].head(10)
    with pytest.raises(InsufficientHistoryError):
        predict_next_day(bundle, short, "Delhi")


def test_unknown_city_raises(trained, cleaned_sample):
    bundle = load_model_bundle(trained[1])
    with pytest.raises(InsufficientHistoryError):
        predict_next_day(bundle, cleaned_sample, "Atlantis")


def test_missing_model_file_has_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_pipeline"):
        load_model_bundle(tmp_path / "nope.joblib")
