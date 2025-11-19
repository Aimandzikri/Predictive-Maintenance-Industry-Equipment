# Architecture Documentation

## Overview

This predictive maintenance system follows a modular architecture that separates data preprocessing, model training, and inference into distinct components. The system processes NASA CMAPSS turbofan engine data to predict Remaining Useful Life (RUL) using XGBoost regression with rolling window features.

## System Architecture

```mermaid
graph TD
    A[Raw NASA Data] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    D --> E[Model Artifacts]
    E --> F[Streamlit Dashboard]
    
    B --> B1[Data Cleaning]
    B --> B2[RUL Calculation]
    B --> B3[Constant Sensor Removal]
    
    C --> C1[Rolling Window Features]
    C --> C2[Feature Scaling]
    
    D --> D1[XGBoost Training]
    D --> D2[Model Evaluation]
    
    E --> E1[Model JSON]
    E --> E2[Scaler PKL]
    E --> E3[Feature Names]
    E --> E4[Feature Importance]
    
    F --> F1[Real-time Predictions]
    F --> F2[Visualizations]
    F --> F3[Performance Metrics]
```

## Module Responsibilities

### 1. Data Preprocessing (`src/preprocess.py`)

**Purpose**: Transform raw NASA CMAPSS data into clean, analysis-ready datasets.

**Key Functions**:
- `load_data()`: Loads raw training and test data from text files
- `calculate_rul()`: Computes Remaining Useful Life with optional capping
- `remove_constant_sensors()`: Identifies and removes sensors with zero variance
- `main()`: Orchestrates the preprocessing pipeline

**Input**: Raw FD001 dataset files
**Output**: 
- `data/processed/train_processed.csv`
- `data/processed/test_processed.csv`

**Data Transformations**:
- RUL calculation: `max_cycles - current_cycle` with 125-cycle cap
- Removal of constant sensors (sensors with zero variance)
- Column naming standardization (unit_id, time_in_cycles, op_setting_*, sensor_*)

### 2. Model Training (`src/train.py`)

**Purpose**: Train XGBoost regression model with engineered features.

**Key Functions**:
- `load_data()`: Loads preprocessed training data
- `create_rolling_features()`: Creates rolling window statistics (mean, std)
- `train_model()`: Trains XGBoost with hist tree method
- `evaluate_model()`: Calculates RMSE performance metrics
- `save_artifacts()`: Persists model components

**Feature Engineering**:
- Rolling window features (5-cycle window) for 19 key sensors and settings
- Features: `{sensor/setting}_rolling_mean`, `{sensor/setting}_rolling_std`
- Total features: 59 (from original 21)

**Model Configuration**:
- Algorithm: XGBoost with `tree_method='hist'`
- Parameters: n_estimators=100, max_depth=4, learning_rate=0.1
- Memory optimization: DMatrix format, early stopping

**Output Artifacts**:
- `models/xgboost_model.json`: Trained XGBoost model
- `models/scaler.pkl`: MinMaxScaler for feature normalization
- `models/feature_names.json`: List of engineered feature names
- `models/feature_importance.json`: Feature importance scores

### 3. Interactive Dashboard (`src/app.py`)

**Purpose**: Provide real-time RUL predictions and visual analytics.

**Key Components**:
- `@st.cache_resource load_model()`: Cached model artifact loading
- `@st.cache_data load_data()`: Cached test data loading
- `create_rolling_features()`: Real-time feature engineering for predictions
- `create_gauge_chart()`: RUL status visualization
- `plot_sensor_trends()`: Time series sensor analysis

**Features**:
- Engine and cycle selection interface
- Real-time RUL predictions with confidence intervals
- Color-coded status gauges (Green >100, Amber 30-100, Red <30)
- Sensor trend analysis with Plotly
- Feature importance visualization
- Performance metrics (RMSE, MAE, accuracy within ±30 cycles)

**Caching Strategy**:
- Model artifacts cached with `@st.cache_resource` (persist across sessions)
- Data loading cached with `@st.cache_data` (persist until data changes)

## Data Flow

### Training Pipeline
1. **Raw Data Ingestion**: Load NASA FD001 dataset (train/test splits)
2. **Preprocessing**: Clean data, calculate RUL, remove constant sensors
3. **Feature Engineering**: Create rolling window features (5-cycle statistics)
4. **Scaling**: Apply MinMaxScaler to all engineered features
5. **Model Training**: Train XGBoost with optimized parameters
6. **Artifact Persistence**: Save model, scaler, and metadata

### Inference Pipeline
1. **Model Loading**: Load cached model artifacts
2. **Data Selection**: User selects engine and cycle
3. **Feature Engineering**: Apply same rolling window transformations
4. **Scaling**: Use saved scaler for feature normalization
5. **Prediction**: Generate RUL prediction with XGBoost model
6. **Visualization**: Display results with interactive charts

## Performance Optimizations

### Memory Management
- **Vectorized Operations**: Pandas/numpy vectorized feature engineering
- **Efficient Data Structures**: XGBoost DMatrix for memory-efficient training
- **Streaming Processing**: Process engines individually to reduce memory footprint
- **Caching**: Streamlit caching for model artifacts and data loading

### Computational Efficiency
- **Histogram Tree Method**: `tree_method='hist'` for faster XGBoost training
- **Parallel Processing**: `n_jobs=-1` for multi-core utilization
- **Early Stopping**: Prevent overfitting and reduce training time
- **Optimized Parameters**: Reduced n_estimators and max_depth for faster training

## Security Considerations

### Dependency Management
- **Minimal Dependencies**: Only essential packages included
- **Version Pinning**: Requirements specify exact package versions
- **Regular Updates**: Dependencies monitored for security patches

### Data Security
- **Local Processing**: All data processing occurs locally
- **No External APIs**: No network calls to external services
- **Input Validation**: Data validation in preprocessing pipeline

## Scalability Considerations

### Current Limitations
- Single dataset (FD001) processing
- In-memory data processing
- Single-machine training

### Future Scalability
- **Multi-dataset Support**: Extend to FD002, FD003, FD004
- **Distributed Training**: Spark/Dask for larger datasets
- **Model Versioning**: MLflow integration for experiment tracking
- **API Deployment**: REST API for enterprise integration

## Technology Stack

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: XGBoost, Scikit-learn
- **Visualization**: Plotly, Streamlit
- **Persistence**: Joblib, JSON
- **Monitoring**: Logging, Memory profiling with psutil

## Development Workflow

1. **Environment Setup**: Virtual environment with requirements.txt
2. **Data Preparation**: Run preprocessing script
3. **Model Training**: Execute training pipeline
4. **Local Testing**: Run Streamlit dashboard
5. **Deployment**: Deploy to Streamlit Cloud

## Monitoring and Logging

- **Training Logs**: Comprehensive logging to training.log file
- **Memory Monitoring**: psutil integration for resource tracking
- **Progress Tracking**: Step-by-step pipeline progress indicators
- **Error Handling**: Try-catch blocks with detailed error messages
