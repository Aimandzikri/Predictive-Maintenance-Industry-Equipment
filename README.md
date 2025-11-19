# Predictive Maintenance for Turbofan Engines

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_red.svg)](https://predictivemaintenance-industry.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/Demo-Video-red)](https://youtu.be/j2kfLIAS0PY)

An AI-powered predictive maintenance system that predicts **Remaining Useful Life (RUL)** for turbofan engines using NASA CMAPSS data. The system uses XGBoost with rolling window features to provide accurate, real-time predictions through an interactive Streamlit dashboard.

## 🎯 Why This Matters

Traditional maintenance follows fixed schedules or reacts to failures—both approaches are costly and risky. This system enables **predictive maintenance** by:

- **Preventing catastrophic failures** through early detection
- **Reducing maintenance costs** by servicing only when needed  
- **Optimizing fleet operations** with data-driven scheduling
- **Improving safety** with continuous health monitoring

## 🚀 Quick Start

```bash
# Clone and setup
git clone <repository-url>
cd predictive-maintenance
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r src/requirements.txt

# Prepare data and train model
python src/preprocess.py
python src/train.py

# Launch dashboard
streamlit run src/app.py
```

## 📊 Model Performance

| Metric | Value | Description |
|--------|-------|-------------|
| **RMSE** | 9.76 cycles | Average prediction error |
| **MAE** | ~7.5 cycles | Typical deviation from actual |
| **±30 cycles accuracy** | ~85% | Predictions within maintenance window |
| **Training time** | 2 seconds | Full pipeline training |
| **Prediction latency** | <1ms | Real-time inference |

## 🏗️ System Architecture

```mermaid
graph LR
    A[NASA Data] --> B[Preprocessing]
    B --> C[Feature Engineering]
    C --> D[XGBoost Training]
    D --> E[Model Artifacts]
    E --> F[Streamlit Dashboard]
    
    B --> B1[RUL Calculation]
    B --> B2[Sensor Cleaning]
    C --> C1[Rolling Features]
    C --> C2[Feature Scaling]
    D --> D1[Model Evaluation]
```

### Key Components

- **📁 Data Processing (`src/preprocess.py`)**: Clean raw NASA data, compute RUL, remove constant sensors
- **🤖 Model Training (`src/train.py`)**: Engineer rolling window features, train XGBoost with optimized parameters
- **📈 Interactive Dashboard (`src/app.py`)**: Real-time predictions with visual analytics
- **📚 Documentation (`docs/`)**: Complete architecture, data dictionary, and model card

## 🎛️ Dashboard Features

### Core Functionality
- **Engine Selection**: Browse all 100 test engines
- **Time Navigation**: Slide through operational cycles
- **Real-time Predictions**: Instant RUL calculations
- **Status Gauges**: Color-coded health indicators

### Visual Analytics
- **Sensor Trends**: Interactive time-series plots for key sensors
- **Feature Importance**: Bar charts showing predictive drivers
- **Performance Metrics**: RMSE, MAE, and accuracy statistics
- **Error Analysis**: Prediction vs. actual RUL comparisons

### Status Indicators
- 🟢 **Green**: RUL > 100 cycles (healthy)
- 🟡 **Amber**: RUL 30-100 cycles (monitor)
- 🔴 **Red**: RUL < 30 cycles (action required)

## 📋 Repository Structure

```
predictive-maintenance/
├── 📁 data/                     # NASA CMAPSS dataset
│   ├── 📄 train_FD001.txt       # Raw training data
│   ├── 📄 test_FD001.txt        # Raw test data
│   ├── 📄 RUL_FD001.txt         # Ground truth RUL
│   └── 📁 processed/            # Cleaned datasets
│       ├── 📄 train_processed.csv
│       └── 📄 test_processed.csv
├── 📁 models/                   # Trained model artifacts
│   ├── 📄 xgboost_model.json    # XGBoost model
│   ├── 📄 scaler.pkl            # Feature scaler
│   ├── 📄 feature_names.json    # Feature definitions
│   ├── 📄 feature_importance.json
│   └── 📄 metrics.json          # Performance metrics
├── 📁 src/                      # Source code
│   ├── 📄 preprocess.py         # Data preprocessing
│   ├── 📄 train.py              # Model training
│   ├── 📄 app.py                # Streamlit dashboard
│   └── 📄 requirements.txt      # Dependencies
├── 📁 docs/                     # Documentation
│   ├── 📄 ARCHITECTURE.md       # System design
│   ├── 📄 DATA_DICTIONARY.md    # Feature definitions
│   └── 📄 MODEL_CARD.md         # Model details
├── 📄 README.md                 # This file
├── 📄 .gitignore
└── 📄 training.log              # Training logs
```

## 🔧 Advanced Usage

### Custom Training Parameters

```bash
# Modify training parameters in src/train.py
python src/train.py

# Key parameters to tune:
# - WINDOW_SIZE: Rolling window length (default: 5)
# - RUL_CAP: RUL capping threshold (default: 125)
# - XGBoost hyperparameters in train_model()
```

### Feature Engineering Details

The system creates **59 engineered features** from 19 active sensors:

- **Rolling Means**: 5-cycle average trends
- **Rolling Std**: 5-cycle volatility measures  
- **Temporal Features**: unit_id, time_in_cycles
- **Operational Settings**: 3 normalized settings

**Top Predictive Features**:
1. `sensor_14_rolling_mean` (Physical core speed trend)
2. `sensor_09_rolling_mean` (Core speed trend)
3. `sensor_11_rolling_mean` (HPC pressure trend)

### Performance Optimizations

- **Memory Efficiency**: XGBoost histogram tree method
- **Vectorized Operations**: Pandas/numpy feature engineering
- **Smart Caching**: Streamlit caching for model artifacts
- **Parallel Processing**: Multi-core XGBoost training

## 🔒 Security & Best Practices

### Dependency Management
- **Version Pinning**: All dependencies specified in requirements.txt
- **Minimal Dependencies**: Only essential packages included
- **Regular Updates**: Monitor for security patches

### Data Security  
- **Local Processing**: No external API calls or data transmission
- **Input Validation**: Comprehensive data validation in preprocessing
- **Artifact Integrity**: Model artifacts saved with version control

### Code Quality
- **Type Hints**: Full type annotations for maintainability
- **Error Handling**: Comprehensive try-catch blocks with logging
- **Documentation**: Detailed docstrings and inline comments

## 📖 Documentation

| Document | Description |
|----------|-------------|
| **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** | System design, data flow, and module responsibilities |
| **[DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)** | Complete feature definitions and sensor descriptions |
| **[MODEL_CARD.md](docs/MODEL_CARD.md)** | Model details, limitations, and ethical considerations |

## 🧪 Testing & Validation

### Model Validation
- **Cross-Engine Testing**: Validated on unseen engine units
- **Performance Metrics**: RMSE, MAE, accuracy thresholds
- **Robustness Checks**: Handles missing data and edge cases

### Data Quality
- **Missing Values**: Zero missing values in processed data
- **Outlier Handling**: Natural smoothing through rolling windows
- **Feature Scaling**: Consistent MinMax normalization

## 🚀 Deployment Options

### Streamlit Cloud (Recommended)
```bash
# Deploy to Streamlit Cloud
streamlit run src/app.py --server.port 8501
```

### Local Development
```bash
# Run locally with debugging
streamlit run src/app.py --server.headless false --server.port 8501
```

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY src/requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "src/app.py"]
```

## 🤝 Contributing

### Development Workflow
1. **Fork** the repository
2. **Create** feature branch: `git checkout -b feature-name`
3. **Make** changes with appropriate tests
4. **Commit** with descriptive messages
5. **Push** and create **Pull Request**

### Code Standards
- **Python 3.8+** compatibility required
- **PEP 8** style guidelines
- **Type hints** for all functions
- **Unit tests** for new features
- **Documentation** updates for API changes

## 📊 Model Insights

### Feature Analysis
- **Sensor 14** (Physical core speed) shows highest importance
- **Rolling features** outperform raw sensor readings
- **Time-based features** (unit_id, cycles) provide crucial context

### Performance Patterns
- **Better accuracy** for mid-life engines (30-100 cycles RUL)
- **Consistent performance** across different engine units
- **Fast inference** suitable for real-time applications

## 🔮 Future Enhancements

### Planned Features
- **Multi-dataset Support**: Extend to FD002, FD003, FD004
- **Uncertainty Quantification**: Prediction confidence intervals
- **Advanced Features**: Frequency domain, anomaly detection
- **API Deployment**: REST endpoints for enterprise integration

### Research Directions
- **Deep Learning**: LSTM/Transformer architectures
- **Transfer Learning**: Adapt to different engine types
- **Explainable AI**: SHAP values for model interpretation
- **Fleet Optimization**: Multi-engine maintenance scheduling

## 📄 License

This project uses NASA CMAPSS data for research purposes. Please refer to the NASA data usage guidelines for commercial applications.

## 📞 Support

- **📖 Documentation**: See the `docs/` directory for detailed guides
- **🐛 Issues**: Report bugs through GitHub Issues
- **💬 Discussions**: Use GitHub Discussions for questions
- **📧 Contact**: For enterprise inquiries, see project contacts

---

**⚡ Powered by XGBoost | 📊 NASA CMAPSS Data | 🎯 Predictive Maintenance**

**Last Updated**: June 2025 | **Version**: 1.0
