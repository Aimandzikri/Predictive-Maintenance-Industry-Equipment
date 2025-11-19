# Data Preprocessing Guide

## Overview

The preprocessing module provides a modular, reusable pipeline for processing NASA CMAPSS turbofan datasets (FD001-FD004). It automatically infers schema from data files, removes constant columns, calculates RUL targets, and persists metadata for reproducibility.

## Quick Start

### Process a Single Dataset

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001
```

Or use the convenience script:

```bash
./preprocess_cli.sh --dataset FD001
```

### Process Multiple Datasets

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001 FD002 FD003 FD004
```

## Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--dataset` | Dataset identifier(s) (required) | None |
| `--rul-cap` | Maximum RUL value for capping | 125 |
| `--output` | Output directory for processed files | `data/processed` |
| `--data-dir` | Directory containing raw data files | `data` |
| `--no-remove-constant` | Keep constant-value columns | False (removes them) |
| `--apply-scaling` | Apply MinMax scaling to features | False (scaling done in training) |

## Output Structure

For each dataset, the preprocessing creates:

```
data/processed/
└── FD001/
    ├── train.csv          # Processed training data with RUL column
    ├── test.csv           # Processed test data
    └── metadata.json      # Preprocessing metadata and configuration
```

### Metadata File

The `metadata.json` file captures all preprocessing decisions:

```json
{
  "dataset": "FD001",
  "timestamp": "2025-11-19T00:44:16.400606",
  "preprocessing_config": {
    "rul_cap": 125,
    "remove_constant_columns": true,
    "apply_scaling": false
  },
  "data_info": {
    "num_train_samples": 20631,
    "num_test_samples": 13096,
    "original_columns": [...],
    "removed_columns": ["op_setting_3", "sensor_01", ...],
    "final_num_columns": 21
  },
  "version": "1.0"
}
```

## Features

### 1. Schema Inference

The preprocessing automatically detects the number of sensors from the raw data file, eliminating hard-coded column definitions:

```python
# Automatically detects: unit_id, time_in_cycles, 3 settings, N sensors
columns = infer_column_names(train_path)
```

### 2. RUL Calculation

Remaining Useful Life is calculated as the difference between the maximum cycle and current cycle for each engine unit, with optional capping:

```python
rul = max_cycle - current_cycle
rul = rul.clip(upper=rul_cap)  # Optional capping
```

### 3. Constant Column Removal

Columns with zero variance (constant values) are automatically identified and removed to reduce dimensionality:

- FD001: Removes 5 constant columns
- FD002: No constant columns
- FD003: Removes 4 constant columns
- FD004: No constant columns

### 4. Validation

File presence is validated before processing with helpful error messages:

```
FileNotFoundError: Training data not found: data/train_FD999.txt
Expected file: train_FD999.txt in data
```

## Examples

### Custom RUL Cap

Cap RUL at 100 cycles instead of the default 125:

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess \
  --dataset FD001 \
  --rul-cap 100
```

### Custom Output Directory

Save processed files to a custom location:

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess \
  --dataset FD001 \
  --output experiments/preprocessing_v2
```

### Keep Constant Columns

Disable automatic removal of constant columns:

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess \
  --dataset FD001 \
  --no-remove-constant
```

### Process All Datasets

Process all four FD00x datasets in one command:

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess \
  --dataset FD001 FD002 FD003 FD004
```

## Programmatic Usage

The preprocessing module can also be used programmatically:

```python
from pathlib import Path
from predictive_maintenance.data.preprocess import (
    PreprocessConfig,
    preprocess_datasets
)

# Create configuration
config = PreprocessConfig(
    datasets=['FD001', 'FD002'],
    rul_cap=125,
    output_dir=Path('data/processed'),
    remove_constant_columns=True,
    apply_scaling=False,
    data_dir=Path('data')
)

# Run preprocessing
preprocess_datasets(config)
```

## Backward Compatibility

The legacy `src/preprocess.py` script is maintained for backward compatibility and automatically redirects to the new modular system:

```bash
python src/preprocess.py  # Still works, but deprecated
```

This script:
1. Processes FD001 with default settings
2. Saves to the new dataset-specific directory structure
3. Copies files to legacy locations for compatibility with existing workflows

## Integration with Training Pipeline

The training pipeline (`train.py`) can be updated to use the new directory structure:

```python
# Load from dataset-specific directory
DATA_DIR = Path("data/processed/FD001")
train_df = pd.read_csv(DATA_DIR / "train.csv")
```

Or continue using the legacy paths if the backward-compatibility wrapper was used:

```python
# Legacy path (maintained by wrapper)
DATA_DIR = Path("data/processed")
train_df = pd.read_csv(DATA_DIR / "train_processed.csv")
```

## Troubleshooting

### Module Not Found Error

If you get `ModuleNotFoundError: No module named 'predictive_maintenance'`, ensure you set PYTHONPATH:

```bash
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001
```

Or use the convenience script which handles this automatically:

```bash
./preprocess_cli.sh --dataset FD001
```

### File Not Found Error

Ensure the raw data files exist in the specified data directory:

```bash
ls data/
# Should show: train_FD001.txt, test_FD001.txt, RUL_FD001.txt
```

## Next Steps

After preprocessing:

1. **Train a model**: `python src/train.py`
2. **Launch dashboard**: `streamlit run src/app.py`
3. **Inspect metadata**: Check `data/processed/<dataset>/metadata.json` for preprocessing details
