"""
Model training script for Predictive Maintenance project.

This script now enforces leak-free training by dropping identifier columns
before fitting, performs group-aware splitting, logs detailed metrics, and
saves reproducible configuration/metric artifacts for downstream analysis.
"""
import argparse
import json
import joblib
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)

# Defaults / constants
DEFAULT_RANDOM_STATE = 42
DEFAULT_VAL_SIZE = 0.2
DEFAULT_THRESHOLD = 30
DEFAULT_WINDOW_SIZE = 5
DEFAULT_NUM_BOOST_ROUND = 400
DEFAULT_EARLY_STOPPING = 50

FEATURES_TO_SCALE = [
    'op_setting_1', 'op_setting_2',
    'sensor_02', 'sensor_03', 'sensor_04', 'sensor_05',
    'sensor_06', 'sensor_07', 'sensor_08', 'sensor_09',
    'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14',
    'sensor_15', 'sensor_16', 'sensor_17', 'sensor_20', 'sensor_21'
]
METADATA_COLUMNS = ['unit_id', 'time_in_cycles']

# Paths
DATA_DIR = Path("data/processed")
RAW_DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR = MODEL_DIR / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH = MODEL_DIR / "metrics.json"
TRAINING_CONFIG_PATH = MODEL_DIR / "training_config.json"


def _get_env_value(var_name: str, cast, default):
    """Best-effort environment variable parsing."""
    value = os.getenv(var_name)
    if value is None:
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        logger.warning("Invalid value for %s=%s. Falling back to %s.", var_name, value, default)
        return default


def _get_env_bool(var_name: str, default: bool) -> bool:
    value = os.getenv(var_name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    logger.warning("Invalid boolean for %s=%s. Using default %s.", var_name, value, default)
    return default


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with environment variable fallbacks."""
    parser = argparse.ArgumentParser(description="Train the turbofan RUL regressor with leak-free metrics.")

    env_val_size = _get_env_value("TRAIN_VAL_SIZE", float, DEFAULT_VAL_SIZE)
    env_seed = _get_env_value("TRAIN_RANDOM_SEED", int, DEFAULT_RANDOM_STATE)
    env_threshold = _get_env_value("TRAIN_THRESHOLD", int, DEFAULT_THRESHOLD)
    env_window = _get_env_value("TRAIN_WINDOW_SIZE", int, DEFAULT_WINDOW_SIZE)
    env_num_boost = _get_env_value("TRAIN_NUM_BOOST_ROUND", int, DEFAULT_NUM_BOOST_ROUND)
    env_esr = _get_env_value("TRAIN_EARLY_STOPPING", int, DEFAULT_EARLY_STOPPING)
    env_eval_test = _get_env_bool("TRAIN_EVAL_TEST", True)

    parser.add_argument("--val-size", type=float, default=env_val_size,
                        help="Validation split ratio (GroupShuffleSplit test_size). Default env TRAIN_VAL_SIZE or 0.2.")
    parser.add_argument("--random-seed", type=int, default=env_seed,
                        help="Global random seed. Default env TRAIN_RANDOM_SEED or 42.")
    parser.add_argument("--threshold-cycles", type=int, default=env_threshold,
                        help="Threshold for ±N accuracy metric. Default env TRAIN_THRESHOLD or 30.")
    parser.add_argument("--window-size", type=int, default=env_window,
                        help="Rolling window size in cycles. Default env TRAIN_WINDOW_SIZE or 5.")
    parser.add_argument("--num-boost-round", type=int, default=env_num_boost,
                        help="Maximum boosting rounds. Default env TRAIN_NUM_BOOST_ROUND or 400.")
    parser.add_argument("--early-stopping-rounds", type=int, default=env_esr,
                        help="Early stopping patience. Default env TRAIN_EARLY_STOPPING or 50.")
    parser.add_argument("--eval-test", dest="eval_test", action="store_true",
                        help="Evaluate on the processed NASA test split (default if TRAIN_EVAL_TEST=true).")
    parser.add_argument("--skip-test-eval", dest="eval_test", action="store_false",
                        help="Disable test-set evaluation even if TRAIN_EVAL_TEST=true.")
    parser.set_defaults(eval_test=env_eval_test)

    args = parser.parse_args()

    if not 0 < args.val_size < 0.5:
        parser.error("--val-size must be between 0 and 0.5 (exclusive).")
    if args.threshold_cycles <= 0:
        parser.error("--threshold-cycles must be > 0.")
    if args.window_size < 1:
        parser.error("--window-size must be >= 1.")
    if args.num_boost_round <= 0:
        parser.error("--num-boost-round must be > 0.")
    if args.early_stopping_rounds <= 0:
        parser.error("--early-stopping-rounds must be > 0.")

    return args


def load_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load preprocessed training data."""
    logger.info("Loading preprocessed training data...")
    train_path = DATA_DIR / "train_processed.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found at {train_path}")

    train_df = pd.read_csv(train_path)
    if 'RUL' not in train_df.columns:
        raise ValueError("RUL column not found in training data. Run preprocess first.")

    X = train_df.drop(columns=['RUL'])
    y = train_df['RUL']
    logger.info("Loaded %s samples with %s raw columns.", len(X), len(X.columns))
    return X, y


def add_test_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Attach per-cycle RUL to the processed test split using NASA ground-truth offsets."""
    rul_path = RAW_DATA_DIR / "RUL_FD001.txt"
    if not rul_path.exists():
        raise FileNotFoundError(f"Ground-truth RUL file not found at {rul_path}")

    rul_values = pd.read_csv(rul_path, header=None, names=['RUL'])['RUL'].tolist()
    rul_map = {idx + 1: value for idx, value in enumerate(rul_values)}

    df = df.copy()
    max_cycles = df.groupby('unit_id')['time_in_cycles'].transform('max')
    df['rul_offset'] = df['unit_id'].map(rul_map)
    df['RUL'] = (df['rul_offset'] + (max_cycles - df['time_in_cycles'])).astype(int)
    df = df.drop(columns=['rul_offset'])
    return df


def load_test_split(window: int) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load processed test data, attach RUL labels, and build rolling features."""
    logger.info("Loading processed test data for evaluation...")
    test_path = DATA_DIR / "test_processed.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found at {test_path}")

    test_df = pd.read_csv(test_path)
    test_df = add_test_rul(test_df)

    X = test_df.drop(columns=['RUL'])
    y = test_df['RUL']
    X_engineered, y_aligned = create_rolling_features(X, y, window=window)

    metadata = X_engineered[METADATA_COLUMNS].reset_index(drop=True)
    features = X_engineered.drop(columns=METADATA_COLUMNS).reset_index(drop=True)
    y_aligned = y_aligned.reset_index(drop=True)

    return features, y_aligned, metadata


def create_rolling_features(df: pd.DataFrame, y: Optional[pd.Series] = None, window: int = DEFAULT_WINDOW_SIZE) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Create rolling-window features per engine for the selected sensors."""
    logger.info("Creating rolling window features (window=%s)...", window)
    df = df.copy()
    y = y.copy() if y is not None else None

    rolling_cols = METADATA_COLUMNS + [col for col in FEATURES_TO_SCALE if col in df.columns]
    df = df[rolling_cols].copy()
    df = df.sort_values(METADATA_COLUMNS)

    results: List[pd.DataFrame] = []
    y_results: List[pd.Series] = []

    for unit_id in df['unit_id'].unique():
        mask = df['unit_id'] == unit_id
        group = df.loc[mask].copy()

        if y is not None:
            y_group = y.loc[mask].iloc[window - 1:].copy()

        for sensor in FEATURES_TO_SCALE:
            if sensor not in group.columns:
                continue
            group[f'{sensor}_rolling_mean'] = group[sensor].rolling(window=window, min_periods=1).mean()
            group[f'{sensor}_rolling_std'] = group[sensor].rolling(window=window, min_periods=1).std().fillna(0)

        group = group.iloc[window - 1:]
        results.append(group)
        if y is not None:
            y_results.append(y_group)

    result_df = pd.concat(results).sort_values(METADATA_COLUMNS)
    y_aligned = pd.concat(y_results).sort_index() if y_results else None
    return result_df, y_aligned


def log_memory_usage():
    """Log current memory usage if psutil is available."""
    try:
        import psutil  # type: ignore
    except ImportError:
        logger.debug("psutil not installed; skipping memory usage logging.")
        return
    process = psutil.Process()
    mem_info = process.memory_info()
    logger.info("Memory usage: %.2f MB", mem_info.rss / (1024 * 1024))


def group_split(features: pd.DataFrame, y: pd.Series, metadata: pd.DataFrame, val_size: float, random_state: int):
    """Split data into train/validation ensuring engine-level separation."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(features, y, groups=metadata['unit_id']))

    def _subset(idx):
        return (
            features.iloc[idx].reset_index(drop=True),
            y.iloc[idx].reset_index(drop=True),
            metadata.iloc[idx].reset_index(drop=True)
        )

    return _subset(train_idx) + _subset(val_idx)


def build_model_params(random_state: int) -> Dict[str, Any]:
    """Default XGBoost hyperparameters."""
    return {
        'objective': 'reg:squarederror',
        'max_depth': 4,
        'learning_rate': 0.08,
        'subsample': 0.9,
        'colsample_bytree': 0.85,
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'seed': random_state,
        'gamma': 0.0,
        'min_child_weight': 1.0,
    }


def train_model(
    dtrain: xgb.DMatrix,
    dval: xgb.DMatrix,
    params: Dict[str, Any],
    num_boost_round: int,
    early_stopping_rounds: int
) -> Tuple[xgb.Booster, Dict[str, float]]:
    """Train XGBoost with validation-based early stopping."""
    evals = [(dtrain, 'train'), (dval, 'validation')]
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=evals,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=25,
    )
    importance = booster.get_score(importance_type='gain')
    return booster, importance


def best_ntree_limit(booster: xgb.Booster, fallback: int) -> int:
    limit = getattr(booster, 'best_ntree_limit', None)
    if limit is None or limit == 0:
        return fallback
    return limit


def predict(booster: xgb.Booster, dmatrix: xgb.DMatrix) -> np.ndarray:
    limit = best_ntree_limit(booster, booster.num_boosted_rounds())
    return booster.predict(dmatrix, ntree_limit=limit)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    mask = y_true != 0
    if not np.any(mask):
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: int) -> Dict[str, Optional[float]]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)
    within = float(np.mean(np.abs(y_true - y_pred) <= threshold) * 100)
    return {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'within_threshold_pct': within,
        'count': int(len(y_true)),
    }


def align_feature_frame(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0.0
    extra_cols = [col for col in df.columns if col not in feature_names]
    if extra_cols:
        logger.warning("Dropping unexpected feature columns: %s", extra_cols)
        df = df.drop(columns=extra_cols)
    return df[feature_names]


def save_artifacts(booster: xgb.Booster, scaler: MinMaxScaler, feature_importance: Dict[str, float], feature_names: List[str]):
    logger.info("Saving model artifacts to %s", MODEL_DIR)
    booster.save_model(MODEL_DIR / "xgboost_model.json")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    with open(MODEL_DIR / "feature_importance.json", 'w') as f:
        json.dump(feature_importance, f, indent=2)
    with open(MODEL_DIR / "feature_names.json", 'w') as f:
        json.dump(feature_names, f, indent=2)


def save_json(payload: Dict[str, Any], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved %s", path)


def export_predictions(metadata: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, split_name: str, timestamp: str) -> Optional[Path]:
    if metadata.empty:
        return None
    df = metadata.copy()
    df['true_rul'] = y_true
    df['predicted_rul'] = y_pred
    df['split'] = split_name
    file_path = PREDICTIONS_DIR / f"{split_name}_predictions_{timestamp}.csv"
    df.to_csv(file_path, index=False)
    logger.info("Saved %s predictions to %s", split_name, file_path)
    return file_path


def log_top_features(feature_importance: Dict[str, float], top_k: int = 10):
    if not feature_importance:
        logger.warning("Feature importance dictionary is empty.")
        return
    logger.info("Top %s features (gain):", top_k)
    for idx, (feat, score) in enumerate(sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:top_k], 1):
        logger.info("%s. %s: %.4f", idx, feat, score)


def main():
    start_time = datetime.now()
    args = parse_args()
    np.random.seed(args.random_seed)
    logger.info("Starting training with args: %s", vars(args))

    try:
        logger.info("\n[1/7] Loading data...")
        X_raw, y_raw = load_data()
        log_memory_usage()

        logger.info("\n[2/7] Engineering rolling features...")
        X_engineered, y_aligned = create_rolling_features(X_raw, y_raw, window=args.window_size)
        metadata = X_engineered[METADATA_COLUMNS].reset_index(drop=True)
        features = X_engineered.drop(columns=METADATA_COLUMNS).reset_index(drop=True)
        y_aligned = y_aligned.reset_index(drop=True)
        logger.info("Engineered feature matrix shape (no IDs): %s", features.shape)
        log_memory_usage()

        logger.info("\n[3/7] Group-aware splitting (val_size=%.2f)...", args.val_size)
        X_train, y_train, train_meta, X_val, y_val, val_meta = group_split(
            features, y_aligned, metadata, args.val_size, args.random_seed
        )
        logger.info("Train samples: %s (%s engines)", len(X_train), train_meta['unit_id'].nunique())
        logger.info("Validation samples: %s (%s engines)", len(X_val), val_meta['unit_id'].nunique())

        logger.info("\n[4/7] Scaling features (MinMaxScaler)...")
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        feature_names = X_train.columns.tolist()
        log_memory_usage()

        logger.info("\n[5/7] Training XGBoost model with early stopping...")
        dtrain = xgb.DMatrix(X_train_scaled, label=y_train, feature_names=feature_names, enable_categorical=False)
        dval = xgb.DMatrix(X_val_scaled, label=y_val, feature_names=feature_names, enable_categorical=False)
        model_params = build_model_params(args.random_seed)
        logger.info("XGBoost params: %s", model_params)
        booster, feature_importance = train_model(dtrain, dval, model_params, args.num_boost_round, args.early_stopping_rounds)
        best_iter = getattr(booster, 'best_iteration', None)
        logger.info("Best iteration: %s | Best validation RMSE: %s", best_iter, getattr(booster, 'best_score', 'N/A'))

        logger.info("\n[6/7] Evaluating splits...")
        train_preds = predict(booster, dtrain)
        val_preds = predict(booster, dval)
        metrics_summary: Dict[str, Dict[str, Optional[float]]] = {}
        metrics_summary['train'] = compute_metrics(y_train.to_numpy(), train_preds, args.threshold_cycles)
        metrics_summary['validation'] = compute_metrics(y_val.to_numpy(), val_preds, args.threshold_cycles)
        logger.info("Validation RMSE: %.4f", metrics_summary['validation']['RMSE'])

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        export_predictions(val_meta, y_val, val_preds, 'validation', timestamp)

        test_metrics = None
        if args.eval_test:
            try:
                logger.info("\nRunning optional test-set evaluation...")
                X_test, y_test, test_meta = load_test_split(window=args.window_size)
                X_test = align_feature_frame(X_test, feature_names)
                X_test_scaled = scaler.transform(X_test)
                dtest = xgb.DMatrix(X_test_scaled, label=y_test, feature_names=feature_names, enable_categorical=False)
                test_preds = predict(booster, dtest)
                test_metrics = compute_metrics(y_test.to_numpy(), test_preds, args.threshold_cycles)
                metrics_summary['test'] = test_metrics
                export_predictions(test_meta, y_test, test_preds, 'test', timestamp)
                logger.info("Test RMSE: %.4f", test_metrics['RMSE'])
            except Exception as test_error:
                logger.warning("Test evaluation failed: %s", test_error, exc_info=True)
        else:
            logger.info("Skipping test-set evaluation (disabled).")

        logger.info("\n[7/7] Persisting artifacts and metadata...")
        save_artifacts(booster, scaler, feature_importance, feature_names)

        metrics_payload = {
            'generated_at': datetime.utcnow().isoformat(),
            'threshold_cycles': args.threshold_cycles,
            'validation_split': args.val_size,
            'window_size': args.window_size,
            'best_iteration': best_iter,
            'metrics': metrics_summary,
        }
        save_json(metrics_payload, METRICS_PATH)

        training_config = {
            'generated_at': datetime.utcnow().isoformat(),
            'random_seed': args.random_seed,
            'window_size': args.window_size,
            'validation_split': args.val_size,
            'threshold_cycles': args.threshold_cycles,
            'num_boost_round': args.num_boost_round,
            'early_stopping_rounds': args.early_stopping_rounds,
            'evaluate_test': args.eval_test,
            'feature_count': len(feature_names),
            'features': feature_names,
            'best_iteration': best_iter,
            'best_score': getattr(booster, 'best_score', None),
            'sample_counts': {
                'train': int(len(y_train)),
                'validation': int(len(y_val)),
                'test': int(metrics_summary.get('test', {}).get('count', 0)),
            },
            'xgboost_params': model_params,
        }
        save_json(training_config, TRAINING_CONFIG_PATH)
        log_top_features(feature_importance)

        duration = (datetime.now() - start_time).total_seconds() / 60
        logger.info("Training complete in %.2f minutes.", duration)
        return 0

    except Exception as exc:
        logger.error("Error during training: %s", exc, exc_info=True)
        return 1
    finally:
        logger.info("\n%s\n", "=" * 50)


if __name__ == "__main__":
    logger.info("%s", "=" * 50)
    logger.info("Starting new training session")
    logger.info("%s", "=" * 50)
    sys.exit(main())
