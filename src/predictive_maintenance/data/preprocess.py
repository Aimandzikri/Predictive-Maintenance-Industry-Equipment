"""
Modular data preprocessing for NASA CMAPSS turbofan datasets.

This module provides a reusable preprocessing pipeline with CLI support
for any FD00x dataset, with parameterized configurations and metadata tracking.
"""
import argparse
import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    """Configuration for preprocessing pipeline."""
    datasets: List[str]
    rul_cap: Optional[int] = 125
    output_dir: Path = Path("data/processed")
    remove_constant_columns: bool = True
    apply_scaling: bool = False
    data_dir: Path = Path("data")

    def __post_init__(self):
        """Convert paths to Path objects if they aren't already."""
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)
        if not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)


def infer_column_names(file_path: Path) -> List[str]:
    """
    Infer column names from the raw data file based on column count.
    
    Args:
        file_path: Path to the raw data file
        
    Returns:
        List of column names
    """
    logger.info(f"Inferring column schema from {file_path.name}...")
    
    # Read first line to count columns
    with open(file_path, 'r') as f:
        first_line = f.readline()
        num_columns = len(first_line.split())
    
    # Standard CMAPSS format:
    # unit_id, time_in_cycles, 3 operational settings, N sensors
    num_sensors = num_columns - 2 - 3  # Subtract unit_id, time, and 3 settings
    
    columns = [
        'unit_id', 'time_in_cycles',
        'op_setting_1', 'op_setting_2', 'op_setting_3'
    ] + [f'sensor_{i:02d}' for i in range(1, num_sensors + 1)]
    
    logger.info(f"Detected {num_columns} columns: 2 ID columns, 3 settings, {num_sensors} sensors")
    
    return columns


def validate_dataset_files(dataset: str, config: PreprocessConfig) -> Tuple[Path, Path, Optional[Path]]:
    """
    Validate that required dataset files exist.
    
    Args:
        dataset: Dataset identifier (e.g., 'FD001')
        config: Preprocessing configuration
        
    Returns:
        Tuple of (train_path, test_path, rul_path)
        
    Raises:
        FileNotFoundError: If required files are missing
    """
    train_path = config.data_dir / f"train_{dataset}.txt"
    test_path = config.data_dir / f"test_{dataset}.txt"
    rul_path = config.data_dir / f"RUL_{dataset}.txt"
    
    logger.info(f"Validating dataset files for {dataset}...")
    
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}\n"
            f"Expected file: train_{dataset}.txt in {config.data_dir}"
        )
    
    if not test_path.exists():
        raise FileNotFoundError(
            f"Test data not found: {test_path}\n"
            f"Expected file: test_{dataset}.txt in {config.data_dir}"
        )
    
    # RUL file is optional for processing but typically exists
    if not rul_path.exists():
        logger.warning(f"RUL file not found: {rul_path} (optional)")
        rul_path = None
    
    logger.info(f"✓ Found train_{dataset}.txt")
    logger.info(f"✓ Found test_{dataset}.txt")
    if rul_path:
        logger.info(f"✓ Found RUL_{dataset}.txt")
    
    return train_path, test_path, rul_path


def load_dataset(
    train_path: Path,
    test_path: Path,
    column_names: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw training and test data.
    
    Args:
        train_path: Path to training data file
        test_path: Path to test data file
        column_names: List of column names to use
        
    Returns:
        Tuple of (train_df, test_df)
    """
    logger.info(f"Loading {train_path.name}...")
    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=column_names)
    logger.info(f"  Loaded {len(train_df)} rows, {len(train_df.columns)} columns")
    
    logger.info(f"Loading {test_path.name}...")
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=column_names)
    logger.info(f"  Loaded {len(test_df)} rows, {len(test_df.columns)} columns")
    
    return train_df, test_df


def calculate_rul(df: pd.DataFrame, rul_cap: Optional[int] = None) -> pd.Series:
    """
    Calculate Remaining Useful Life (RUL) for each row.
    
    Args:
        df: Input DataFrame with 'unit_id' and 'time_in_cycles' columns
        rul_cap: Optional cap for RUL values
        
    Returns:
        Series with RUL values
    """
    logger.info("Calculating RUL for training data...")
    
    # Group by unit and find the max cycle for each unit
    max_cycle = df.groupby('unit_id')['time_in_cycles'].max().reset_index()
    max_cycle.columns = ['unit_id', 'max_cycle']
    
    # Merge to get max cycle for each row and calculate RUL
    df_merged = df.merge(max_cycle, on='unit_id', how='left')
    rul = (df_merged['max_cycle'] - df_merged['time_in_cycles']).astype(int)
    
    # Apply RUL cap if specified
    if rul_cap is not None:
        logger.info(f"  Applying RUL cap: {rul_cap}")
        rul = rul.clip(upper=rul_cap)
    
    return rul


def remove_constant_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove columns with constant values (zero standard deviation).
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (filtered DataFrame, list of removed columns)
    """
    logger.info("Identifying constant columns...")
    
    # Calculate standard deviation for each column
    std_dev = df.std()
    
    # Find columns with zero standard deviation (constant values)
    constant_columns = std_dev[std_dev == 0].index.tolist()
    
    if constant_columns:
        logger.info(f"  Removing {len(constant_columns)} constant columns: {constant_columns}")
        filtered_df = df.drop(columns=constant_columns)
    else:
        logger.info("  No constant columns found")
        filtered_df = df
    
    return filtered_df, constant_columns


def create_metadata(
    dataset: str,
    config: PreprocessConfig,
    removed_columns: List[str],
    num_train_samples: int,
    num_test_samples: int,
    column_names: List[str]
) -> dict:
    """
    Create preprocessing metadata dictionary.
    
    Args:
        dataset: Dataset identifier
        config: Preprocessing configuration
        removed_columns: List of columns that were removed
        num_train_samples: Number of training samples
        num_test_samples: Number of test samples
        column_names: Original column names
        
    Returns:
        Metadata dictionary
    """
    metadata = {
        "dataset": dataset,
        "timestamp": datetime.now().isoformat(),
        "preprocessing_config": {
            "rul_cap": config.rul_cap,
            "remove_constant_columns": config.remove_constant_columns,
            "apply_scaling": config.apply_scaling,
        },
        "data_info": {
            "num_train_samples": num_train_samples,
            "num_test_samples": num_test_samples,
            "original_columns": column_names,
            "removed_columns": removed_columns,
            "final_num_columns": len(column_names) - len(removed_columns),
        },
        "version": "1.0"
    }
    
    return metadata


def save_metadata(metadata: dict, output_path: Path) -> None:
    """
    Save metadata to JSON file.
    
    Args:
        metadata: Metadata dictionary
        output_path: Path to save metadata file
    """
    logger.info(f"Saving metadata to {output_path}")
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2)


def preprocess_dataset(dataset: str, config: PreprocessConfig) -> None:
    """
    Preprocess a single dataset.
    
    Args:
        dataset: Dataset identifier (e.g., 'FD001')
        config: Preprocessing configuration
    """
    logger.info("=" * 80)
    logger.info(f"PREPROCESSING DATASET: {dataset}")
    logger.info("=" * 80)
    
    # Step 1: Validate files
    train_path, test_path, rul_path = validate_dataset_files(dataset, config)
    
    # Step 2: Infer column schema
    column_names = infer_column_names(train_path)
    
    # Step 3: Load data
    train_df, test_df = load_dataset(train_path, test_path, column_names)
    
    # Step 4: Calculate RUL for training data
    train_df['RUL'] = calculate_rul(train_df, rul_cap=config.rul_cap)
    
    # Step 5: Remove constant columns if configured
    removed_columns = []
    if config.remove_constant_columns:
        train_df, removed_columns = remove_constant_columns(train_df)
        # Apply same column removal to test data
        test_df = test_df.drop(columns=removed_columns, errors='ignore')
    
    # Step 6: Create output directory for this dataset
    dataset_output_dir = config.output_dir / dataset
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {dataset_output_dir}")
    
    # Step 7: Save processed data
    train_output_path = dataset_output_dir / "train.csv"
    test_output_path = dataset_output_dir / "test.csv"
    
    logger.info(f"Saving processed training data to {train_output_path}")
    train_df.to_csv(train_output_path, index=False)
    
    logger.info(f"Saving processed test data to {test_output_path}")
    test_df.to_csv(test_output_path, index=False)
    
    # Step 8: Create and save metadata
    metadata = create_metadata(
        dataset=dataset,
        config=config,
        removed_columns=removed_columns,
        num_train_samples=len(train_df),
        num_test_samples=len(test_df),
        column_names=column_names
    )
    
    metadata_path = dataset_output_dir / "metadata.json"
    save_metadata(metadata, metadata_path)
    
    # Step 9: Summary
    logger.info("")
    logger.info("✓ Preprocessing complete for " + dataset)
    logger.info(f"  Train samples: {len(train_df)}")
    logger.info(f"  Test samples: {len(test_df)}")
    logger.info(f"  Features: {len(train_df.columns) - 1}")  # Exclude RUL
    logger.info(f"  Output: {dataset_output_dir}")
    logger.info("")


def preprocess_datasets(config: PreprocessConfig) -> None:
    """
    Preprocess multiple datasets according to configuration.
    
    Args:
        config: Preprocessing configuration
    """
    logger.info("Starting preprocessing pipeline")
    logger.info(f"Configuration: {asdict(config)}")
    logger.info("")
    
    # Process each dataset
    for dataset in config.datasets:
        try:
            preprocess_dataset(dataset, config)
        except Exception as e:
            logger.error(f"Failed to preprocess {dataset}: {str(e)}")
            raise
    
    logger.info("=" * 80)
    logger.info(f"ALL DATASETS PROCESSED SUCCESSFULLY ({len(config.datasets)} total)")
    logger.info("=" * 80)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess NASA CMAPSS turbofan datasets for predictive maintenance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single dataset with default settings
  python -m predictive_maintenance.data.preprocess --dataset FD001
  
  # Process multiple datasets
  python -m predictive_maintenance.data.preprocess --dataset FD001 FD002 FD003
  
  # Custom RUL cap and output directory
  python -m predictive_maintenance.data.preprocess --dataset FD001 --rul-cap 130 --output data/custom
  
  # Disable constant column removal
  python -m predictive_maintenance.data.preprocess --dataset FD001 --no-remove-constant
        """
    )
    
    parser.add_argument(
        '--dataset',
        nargs='+',
        required=True,
        help='Dataset identifier(s) (e.g., FD001, FD002, FD003, FD004)'
    )
    
    parser.add_argument(
        '--rul-cap',
        type=int,
        default=125,
        help='Maximum RUL value to cap predictions (default: 125)'
    )
    
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('data/processed'),
        help='Output directory for processed data (default: data/processed)'
    )
    
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=Path('data'),
        help='Directory containing raw data files (default: data)'
    )
    
    parser.add_argument(
        '--no-remove-constant',
        action='store_true',
        help='Do not remove constant columns'
    )
    
    parser.add_argument(
        '--apply-scaling',
        action='store_true',
        help='Apply feature scaling (default: False, scaling done in training)'
    )
    
    return parser.parse_args()


def main():
    """Main entry point for CLI."""
    args = parse_args()
    
    # Create configuration from arguments
    config = PreprocessConfig(
        datasets=args.dataset,
        rul_cap=args.rul_cap,
        output_dir=args.output,
        data_dir=args.data_dir,
        remove_constant_columns=not args.no_remove_constant,
        apply_scaling=args.apply_scaling
    )
    
    try:
        preprocess_datasets(config)
        return 0
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
