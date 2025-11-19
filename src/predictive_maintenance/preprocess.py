"""Data preprocessing utilities for the predictive maintenance project."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .logging import get_logger
from .paths import DATA_DIR, PROCESSED_DATA_DIR

RUL_CAP = 125
LOGGER = get_logger("predictive_maintenance.preprocess", log_file="preprocess.log")

COLUMNS = [
    "unit_id",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i:02d}" for i in range(1, 22)]


def load_data(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw NASA CMAPSS data from disk."""

    train_path = data_dir / "train_FD001.txt"
    test_path = data_dir / "test_FD001.txt"

    if not train_path.exists() or not test_path.exists():
        missing = [str(path) for path in (train_path, test_path) if not path.exists()]
        raise FileNotFoundError(f"Missing required raw data files: {missing}")

    LOGGER.info("Loading raw data from %s", data_dir)
    train_df = pd.read_csv(train_path, sep="\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(test_path, sep="\s+", header=None, names=COLUMNS)
    LOGGER.info("Loaded %s train rows and %s test rows", len(train_df), len(test_df))
    return train_df, test_df


def calculate_rul(df: pd.DataFrame, rul_cap: int | None = None) -> pd.Series:
    """Calculate Remaining Useful Life (RUL) for each observation."""

    max_cycle = df.groupby("unit_id")["time_in_cycles"].max().reset_index()
    max_cycle.columns = ["unit_id", "max_cycle"]
    df = df.merge(max_cycle, on="unit_id", how="left")
    rul = (df["max_cycle"] - df["time_in_cycles"]).astype(int)
    if rul_cap is not None:
        rul = rul.clip(upper=rul_cap)
    return rul


def remove_constant_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop columns whose values never change."""

    std_dev = df.std()
    constant_columns = std_dev[std_dev == 0].index.tolist()
    filtered_df = df.drop(columns=constant_columns)
    return filtered_df, constant_columns


def preprocess_data(rul_cap: int = RUL_CAP) -> Tuple[Path, Path]:
    """Execute the preprocessing pipeline and persist the cleaned datasets."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Saving processed data to %s", PROCESSED_DATA_DIR)

    train_df, test_df = load_data()
    LOGGER.info("Calculating RUL with cap=%s", rul_cap)
    train_df["RUL"] = calculate_rul(train_df, rul_cap=rul_cap)

    LOGGER.info("Removing constant columns")
    train_df, removed_cols = remove_constant_columns(train_df)
    test_df = test_df.drop(columns=removed_cols, errors="ignore")
    if removed_cols:
        LOGGER.info("Removed %s constant columns", len(removed_cols))
    else:
        LOGGER.info("No constant columns removed")

    train_output = PROCESSED_DATA_DIR / "train_processed.csv"
    test_output = PROCESSED_DATA_DIR / "test_processed.csv"

    train_df.to_csv(train_output, index=False)
    test_df.to_csv(test_output, index=False)
    LOGGER.info("Wrote %s and %s", train_output, test_output)
    return train_output, test_output


def main() -> int:
    """CLI entry point for preprocessing."""

    try:
        preprocess_data()
        LOGGER.info("Preprocessing complete")
        return 0
    except Exception:  # noqa: BLE001 - we want to log the stacktrace for CLI usage
        LOGGER.exception("Preprocessing failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
