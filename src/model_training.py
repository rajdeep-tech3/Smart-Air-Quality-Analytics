"""Train, compare, evaluate and save the next-day PM2.5 models.

Models compared
---------------
* Persistence baseline   - "tomorrow equals today" (no learning, the bar to beat)
* Linear Regression
* Random Forest Regressor
* Gradient Boosting Regressor

The data is split CHRONOLOGICALLY: the model is trained on earlier dates and
tested on later dates, exactly like real forecasting. Random shuffling would let
the model "see the future" and give misleadingly good scores.
"""
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import PROJECT_ROOT
from src.feature_engineering import TARGET_COLUMN, get_feature_columns, get_training_rows

RANDOM_SEED = 42
MIN_TRAINING_ROWS = 300   # below this, results would be too unreliable to show
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RESULTS_DIR = PROJECT_ROOT / "reports" / "model_results"
BASELINE_NAME = "Persistence baseline"


class InsufficientDataError(ValueError):
    """Raised when there is not enough history to train or evaluate a model."""


def chronological_split(table, test_fraction=0.2):
    """Split rows by date: the earliest (1 - test_fraction) of days train, the rest test.

    The split is made on calendar dates shared by all cities, so every training
    row is strictly older than every test row.
    Returns (train_df, test_df, split_date).
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    unique_dates = np.sort(table["date"].unique())
    if len(unique_dates) < 10:
        raise InsufficientDataError("At least 10 different dates are needed for a train/test split.")
    split_date = unique_dates[int(len(unique_dates) * (1 - test_fraction))]
    train = table[table["date"] < split_date].reset_index(drop=True)
    test = table[table["date"] >= split_date].reset_index(drop=True)
    if len(train) == 0 or len(test) == 0:
        raise InsufficientDataError("The chronological split produced an empty train or test set.")
    return train, test, pd.Timestamp(split_date)


def build_pipeline(model_name, numeric_columns, categorical_columns, seed=RANDOM_SEED):
    """Create a Scikit-learn pipeline: preprocessing + model.

    * Numeric columns: missing values -> median of the training data, then scaling.
    * Categorical columns (city, season): one-hot encoding. Unknown categories
      seen later are ignored instead of crashing.
    """
    numeric_steps = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_steps, numeric_columns),
        ("categorical", categorical_steps, categorical_columns),
    ])
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(models)}.")
    return Pipeline([("preprocessing", preprocessing), ("model", models[model_name])])


def evaluate_predictions(y_true, y_pred):
    """Return MAE, RMSE and R2 for a set of predictions."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def get_feature_importance(pipeline):
    """Return a DataFrame of feature importances (or absolute coefficients for Linear Regression)."""
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_)
    result = pd.DataFrame({"feature": names, "importance": values})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_compare(table, test_fraction=0.2, seed=RANDOM_SEED):
    """Train all models on the training period and evaluate on the later test period.

    Returns a dictionary with the results table, fitted pipelines, test
    predictions and information about the split.
    """
    rows = get_training_rows(table)
    if len(rows) < MIN_TRAINING_ROWS:
        raise InsufficientDataError(
            f"Only {len(rows)} usable rows were found; at least {MIN_TRAINING_ROWS} are needed. "
            "Provide more days of history per city. No model was trained."
        )
    train, test, split_date = chronological_split(rows, test_fraction)
    if len(test) < 30:
        raise InsufficientDataError("The test period has fewer than 30 rows; evaluation would be unreliable.")
    assert train["date"].max() < test["date"].min(), "Chronological split is broken."

    numeric_columns, categorical_columns = get_feature_columns(rows)
    feature_columns = numeric_columns + categorical_columns
    x_train, y_train = train[feature_columns], train[TARGET_COLUMN]
    x_test, y_test = test[feature_columns], test[TARGET_COLUMN]

    results = [{"model": BASELINE_NAME, **evaluate_predictions(y_test, test["pm25_today"])}]
    pipelines, predictions = {}, {BASELINE_NAME: test["pm25_today"].to_numpy()}
    for name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
        pipeline = build_pipeline(name, numeric_columns, categorical_columns, seed)
        pipeline.fit(x_train, y_train)
        predicted = np.clip(pipeline.predict(x_test), 0, None)  # concentrations cannot be negative
        pipelines[name] = pipeline
        predictions[name] = predicted
        results.append({"model": name, **evaluate_predictions(y_test, predicted)})

    results_table = pd.DataFrame(results)
    ml_only = results_table[results_table["model"] != BASELINE_NAME]
    best_name = ml_only.loc[ml_only["RMSE"].idxmin(), "model"]  # lowest RMSE wins
    baseline_rmse = results_table.loc[results_table["model"] == BASELINE_NAME, "RMSE"].iloc[0]
    best_rmse = ml_only["RMSE"].min()

    test_predictions = test[["city", "date"]].copy()
    test_predictions["actual"] = y_test.to_numpy()
    test_predictions["predicted"] = predictions[best_name]
    test_predictions["baseline"] = predictions[BASELINE_NAME]

    return {
        "results_table": results_table,
        "pipelines": pipelines,
        "best_model_name": best_name,
        "beats_baseline": bool(best_rmse < baseline_rmse),
        "test_predictions": test_predictions,
        "all_test_predictions": predictions,
        "y_test": y_test.to_numpy(),
        "split_date": split_date,
        "n_train": len(train),
        "n_test": len(test),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "cities": sorted(rows["city"].unique()),
        "seed": seed,
    }


def save_model_bundle(outcome, path=MODEL_PATH, data_label="unspecified"):
    """Save the best pipeline and its metadata with Joblib. Returns the file path.

    The pipeline already contains the imputers, scaler and encoder, so loading
    the file is all that is needed to make predictions later.
    """
    best = outcome["best_model_name"]
    bundle = {
        "pipeline": outcome["pipelines"][best],
        "model_name": best,
        "feature_columns": outcome["numeric_columns"] + outcome["categorical_columns"],
        "numeric_columns": outcome["numeric_columns"],
        "categorical_columns": outcome["categorical_columns"],
        "results_table": outcome["results_table"],
        "beats_baseline": outcome["beats_baseline"],
        "test_predictions": outcome["test_predictions"],
        "split_date": outcome["split_date"],
        "n_train": outcome["n_train"],
        "n_test": outcome["n_test"],
        "cities": outcome["cities"],
        "random_seed": outcome["seed"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data_label": data_label,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path=MODEL_PATH):
    """Load a saved model bundle. Raises FileNotFoundError with a helpful message."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. Run `python run_pipeline.py` "
            "or use the 'Train model' button on the ML Prediction page."
        )
    return joblib.load(path)


def save_results(outcome, folder=RESULTS_DIR):
    """Write the comparison table, test predictions and feature importance to CSV files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    outcome["results_table"].to_csv(folder / "model_comparison.csv", index=False)
    outcome["test_predictions"].to_csv(folder / "test_predictions.csv", index=False)
    best = outcome["pipelines"][outcome["best_model_name"]]
    get_feature_importance(best).to_csv(folder / "feature_importance.csv", index=False)
