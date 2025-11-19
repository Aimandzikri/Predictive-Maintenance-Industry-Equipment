# Data Dictionary

## Overview

This document describes the datasets, sensors, and engineered features used in the predictive maintenance system for NASA CMAPSS turbofan engines.

## Dataset Information

### Source Dataset
- **Name**: NASA CMAPSS Commercial Modular Aero-Propulsion System Simulation
- **Subset**: FD001 (Single condition, single fault)
- **Description**: Simulated turbofan engine data under constant operating conditions
- **Time Period**: Continuous operation until failure
- **Units**: 100 training engines, 100 test engines

### Data Structure
- **Training Data**: Time series from engine start to failure
- **Test Data**: Time series truncated before failure
- **Ground Truth**: Final RUL values for test engines

## Raw Data Features

### Operational Settings

| Feature | Description | Range | Units |
|---------|-------------|-------|-------|
| `op_setting_1` | Altitude/operational condition setting | Variable | Normalized |
| `op_setting_2` | Mach number/flight condition | Variable | Normalized |
| `op_setting_3` | Throttle resolver angle | Variable | Normalized |

### Sensor Measurements

| Sensor | Description | Physical Meaning | Units |
|--------|-------------|------------------|-------|
| `sensor_01` | Fan inlet temperature | Total temperature at fan inlet | °R |
| `sensor_02` | LPC outlet temperature | Low pressure compressor outlet | °R |
| `sensor_03` | HPC outlet temperature | High pressure compressor outlet | °R |
| `sensor_04` | LPT outlet temperature | Low pressure turbine outlet | °R |
| `sensor_05` | Fan inlet pressure | Total pressure at fan inlet | psia |
| `sensor_06` | Bypass-duct pressure | Bypass duct pressure | psia |
| `sensor_07` | HPC outlet pressure | High pressure compressor outlet | psia |
| `sensor_08` | Fan speed | Physical fan speed | rpm |
| `sensor_09` | Core speed | Physical core speed | rpm |
| `sensor_10` | Engine pressure ratio | Engine pressure ratio (P50/P2) | — |
| `sensor_11` | HPC outlet static pressure | Static pressure at HPC outlet | psia |
| `sensor_12` | Ratio of fuel flow to Ps30 | Fuel flow to static pressure ratio | pps/psi |
| `sensor_13` | Corrected fan speed | Corrected fan speed | rpm |
| `sensor_14` | Corrected core speed | Corrected core speed | rpm |
| `sensor_15` | Bypass ratio | Bypass ratio | — |
| `sensor_16` | Burner fuel-air ratio | Burner fuel-air ratio | — |
| `sensor_17` | Bleed enthalpy | Bleed enthalpy | — |
| `sensor_18` | Required fan speed | Required fan speed | rpm |
| `sensor_19` | Required fan conversion | Required fan conversion | — |
| `sensor_20` | HPT coolant bleed | High-pressure turbine coolant bleed | lbm/s |
| `sensor_21` | LPT coolant bleed | Low-pressure turbine coolant bleed | lbm/s |

### Constant Sensors (Removed)
The following sensors showed zero variance and were removed during preprocessing:
- `sensor_01`: Fan inlet temperature
- `sensor_05`: Fan inlet pressure  
- `sensor_06`: Bypass-duct pressure
- `sensor_10`: Engine pressure ratio
- `sensor_14`: (Note: This appears in feature importance, indicating it's actually used)
- `sensor_16`, `sensor_18`, `sensor_19`: Various operational ratios

## Engineered Features

### Rolling Window Features

For each key sensor and operational setting, we compute rolling statistics over a 5-cycle window:

#### Rolling Mean Features
**Format**: `{feature_name}_rolling_mean`
**Description**: Average value over the last 5 cycles
**Purpose**: Captures recent trends and smooths noise
**Formula**: `mean(feature[t-4:t+1])`

#### Rolling Standard Deviation Features  
**Format**: `{feature_name}_rolling_std`
**Description**: Variability over the last 5 cycles
**Purpose**: Detects instability and degradation patterns
**Formula**: `std(feature[t-4:t+1])`

### Key Features for Rolling Windows

| Base Feature | Rolling Mean | Rolling Std | Importance Rank |
|--------------|--------------|-------------|----------------|
| `sensor_14` | ✅ | ✅ | 1 |
| `sensor_09` | ✅ | ✅ | 2 |
| `sensor_11` | ✅ | ✅ | 3 |
| `sensor_13` | ✅ | ✅ | 4 |
| `sensor_15` | ✅ | ✅ | 5 |
| `sensor_04` | ✅ | ✅ | 6 |
| `sensor_12` | ✅ | ✅ | 7 |
| `sensor_02` | ✅ | ✅ | 8 |
| `sensor_03` | ✅ | ✅ | 9 |
| `sensor_07` | ✅ | ✅ | 10 |
| `sensor_08` | ✅ | ✅ | 11 |
| `sensor_20` | ✅ | ✅ | 12 |
| `sensor_21` | ✅ | ✅ | 13 |
| `op_setting_1` | ✅ | ✅ | 14 |
| `op_setting_2` | ✅ | ✅ | 15 |

### Temporal Features

| Feature | Description | Range | Units |
|---------|-------------|-------|-------|
| `unit_id` | Engine identifier | 1-100 | — |
| `time_in_cycles` | Current operational cycle | 1-~362 | cycles |
| `RUL` | Remaining Useful Life | 0-125 (capped) | cycles |

## Target Variable

### Remaining Useful Life (RUL)

**Definition**: Number of operational cycles remaining before engine failure

**Calculation**: 
```
RUL = (max_cycles_for_engine) - (current_cycle)
RUL_capped = min(RUL, 125)  # Applied during preprocessing
```

**Rationale for Capping**:
- Prevents model from overfitting to very high RUL values
- Maintenance planning typically focuses on shorter time horizons
- Improves model generalization

**Distribution**:
- Training: 0-125 cycles (capped)
- Test: Ground truth values provided separately

## Data Quality Metrics

### Missing Values
- **Raw Data**: No missing values reported
- **Processed Data**: Complete coverage after preprocessing

### Outlier Handling
- **Rolling Features**: Natural outlier smoothing through window operations
- **Scaling**: MinMaxScaler handles feature range normalization

### Feature Correlation
- **High Correlation**: Rolling means and stds from same base sensor
- **Low Correlation**: Different sensor modalities (temperature vs pressure)
- **Independence**: Unit_id and time_in_cycles provide temporal context

## Data Transformations

### Preprocessing Pipeline
1. **Column Naming**: Standardize to descriptive names
2. **RUL Calculation**: Compute remaining useful life per engine
3. **Constant Removal**: Drop zero-variance sensors
4. **Rolling Features**: Generate window-based statistics
5. **Scaling**: MinMax normalization to [0,1] range

### Feature Scaling
- **Method**: MinMaxScaler
- **Range**: [0, 1] for all engineered features
- **Purpose**: Equal feature contribution to XGBoost model
- **Persistence**: Scaler saved for inference consistency

## Usage Examples

### Training Data Sample
```
unit_id,time_in_cycles,op_setting_1,op_setting_2,op_setting_3,sensor_02,sensor_03,...,RUL
1,1,0.000,0.000,100.0,641.82,1589.7,...,125
1,2,0.000,0.000,100.0,642.15,1590.2,...,124
...
```

### Engineered Features Sample
```
unit_id,time_in_cycles,sensor_02_rolling_mean,sensor_02_rolling_std,sensor_03_rolling_mean,...
1,5,641.95,0.25,1589.95,...
1,6,642.08,0.18,1590.05,...
```

## Data Volume

### Training Set
- **Engines**: 100
- **Total Cycles**: 20,631
- **Features**: 59 (after engineering)
- **File Size**: ~2.9 MB (processed)

### Test Set  
- **Engines**: 100
- **Total Cycles**: 13,096
- **Features**: 59 (after engineering)
- **File Size**: ~1.8 MB (processed)

## Data Access

### File Locations
- **Raw Data**: `data/train_FD001.txt`, `data/test_FD001.txt`
- **Processed Data**: `data/processed/train_processed.csv`, `data/processed/test_processed.csv`
- **Ground Truth**: `data/RUL_FD001.txt`

### Loading Code
```python
# Load processed data
train_df = pd.read_csv('data/processed/train_processed.csv')
test_df = pd.read_csv('data/processed/test_processed.csv')

# Load ground truth
with open('data/RUL_FD001.txt', 'r') as f:
    true_rul = [int(line.strip()) for line in f]
```
