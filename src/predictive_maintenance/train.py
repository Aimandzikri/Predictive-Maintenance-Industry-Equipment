"""Model training pipeline for the predictive maintenance project."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from .logging import get_logger
from .paths import MODELS_DIR, PROCESSED_DATA_DIR

LOGGER = get_logger("predictive_maintenance.train", log_file="train.log")
RANDOM_STATE = 42
WINDOW_SIZE = 5
FEATURES_TO_SCALE = [
    "op_setting_1",
    "op_setting_2",
    "sensor_02",
    "sensor_03",
    "sensor_04",
    "sensor_05",
    "sensor_06",
    "sensor_07",
    "sensor_08",
    "sensor_09",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_16",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(processed_dir: Path = PROCESSED_DATA_DIR) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the processed training split."""

    train_path = processed_dir / "train_processed.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            "Training data not found. Run `predictive-maintenance-preprocess` first."
        )

    LOGGER.info("Loading processed training data from %s", train_path)
    train_df = pd.read_csv(train_path)
    if "RUL" not in train_df.columns:
        raise ValueError("Column 'RUL' missing from training data")

    X = train_df.drop(columns=["RUL"])
    y = train_df["RUL"]

    LOGGER.info("Feature matrix shape: %s, target shape: %s", X.shape, y.shape)
    return X, y


def create_rolling_features(
    df: pd.DataFrame, y: pd.Series | None = None, window: int = WINDOW_SIZE
) -> Tuple[pd.DataFrame, pd.Series | None]:
    """Create rolling window statistics for each engine."""

    LOGGER.info("Creating rolling features with window=%s", window)
    df = df.copy()
    y = y.copy() if y is not None else None

    rolling_cols = ["unit_id", "time_in_cycles"] + [col for col in FEATURES_TO_SCALE if col in df.columns]
    df = df[rolling_cols].copy()
    df = df.sort_values(["unit_id", "time_in_cycles"])

    engineered_rows: List[pd.DataFrame] = []
    y_rows: List[pd.Series] | None = [] if y is not None else None

    for unit_id in df["unit_id"].unique():
        group = df[df["unit_id"] == unit_id].copy()
        if y is not None:
            target_group = y[df["unit_id"] == unit_id].iloc[window - 1 :].copy()

        for sensor in FEATURES_TO_SCALE:
            if sensor not in group.columns:
                continue
            group[f"{sensor}_rolling_mean"] = group[sensor].rolling(window=window, min_periods=1).mean()
            group[f"{sensor}_rolling_std"] = (
                group[sensor].rolling(window=window, min_periods=1).std().fillna(0)
            )

        group = group.iloc[window - 1 :]
        engineered_rows.append(group)
        if y_rows is not None and y is not None:
            y_rows.append(target_group)

    engineered_df = pd.concat(engineered_rows).sort_values(["unit_id", "time_in_cycles"])
    y_aligned = pd.concat(y_rows).sort_index() if y_rows else None
    LOGGER.info("Engineered feature matrix shape: %s", engineered_df.shape)
    return engineered_df, y_aligned


def train_model(
    X: pd.DataFrame, y: pd.Series, params: Dict[str, Any] | None = None
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
    """Train the XGBoost regressor and return feature importances."""

    LOGGER.info("Starting XGBoost training")
    if params is None:
        params = {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "eval_metric": "rmse",
            "early_stopping_rounds": 10,
            "tree_method": "hist",
            "n_jobs": -1,
        }

    dtrain = xgb.DMatrix(X, label=y, enable_categorical=False)
    LOGGER.info("Training progress will be reported every 10 boosting rounds")
    booster = xgb.train(params, dtrain, num_boost_round=params["n_estimators"], verbose_eval=10)
    importance = booster.get_score(importance_type="weight")

    sklearn_model = xgb.XGBRegressor(**params)
    sklearn_model._Booster = booster
    return sklearn_model, importance


def evaluate_model(model: xgb.XGBRegressor, X: pd.DataFrame, y: pd.Series, split: str = "train") -> float:
    """Compute RMSE for the provided dataset."""

    y_pred = model.predict(X)
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    LOGGER.info("%s RMSE: %.2f", split.capitalize(), rmse)
    return rmse


def save_artifacts(
    model: xgb.XGBRegressor,
    scaler: MinMaxScaler,
    feature_importance: Dict[str, float],
    feature_names: List[str],
    output_dir: Path = MODELS_DIR,
) -> None:
    """Persist the trained model and supporting artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Saving model artifacts to %s", output_dir)
    model.save_model(output_dir / "xgboost_model.json")
    joblib.dump(scaler, output_dir / "scaler.pkl")
    with open(output_dir / "feature_importance.json", "w") as fp:
        json.dump(feature_importance, fp, indent=2)
    with open(output_dir / "feature_names.json", "w") as fp:
        json.dump(feature_names, fp, indent=2)


def log_memory_usage() -> None:
    """Log the current memory usage of the process."""

    process = psutil.Process()
    mem_info = process.memory_info()
    LOGGER.info("Memory usage: %.2f MB", mem_info.rss / (1024 * 1024))


def main() -> int:
    """CLI entry point that orchestrates the training workflow."""

    start_time = datetime.now()
    LOGGER.info("Starting model training at %s", start_time.isoformat())
    try:
        LOGGER.info("[1/5] Loading processed data")
        X, y = load_data()
        log_memory_usage()

        LOGGER.info("[2/5] Engineering rolling-window features")
        X_engineered, y_aligned = create_rolling_features(X, y)
        log_memory_usage()

        LOGGER.info("[3/5] Scaling features")
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_engineered)
        X_scaled = pd.DataFrame(X_scaled, columns=X_engineered.columns)
        log_memory_usage()

        LOGGER.info("[4/5] Training model")
        model, feature_importance = train_model(X_scaled, y_aligned)
        log_memory_usage()

        LOGGER.info("[5/5] Evaluating model on training set")
        rmse = evaluate_model(model, X_scaled, y_aligned, split="train")
        LOGGER.info("Training complete with RMSE=%.4f", rmse)

        LOGGER.info("Saving artifacts")
        save_artifacts(model, scaler, feature_importance, X_engineered.columns.tolist())

        duration_minutes = (datetime.now() - start_time).total_seconds() / 60
        LOGGER.info("Training finished in %.2f minutes", duration_minutes)
        if feature_importance:
            LOGGER.info("Top 10 features by importance")
            for idx, (feature, score) in enumerate(
                sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)[:10],
                start=1,
            ):
                LOGGER.info("%s. %s: %.2f", idx, feature, score)
        return 0
    except Exception:  # noqa: BLE001
        LOGGER.exception("Training failed")
        return 1
    finally:
        LOGGER.info("%s", "=" * 50)


if __name__ == "__main__":
    raise SystemExit(main())
