"""
Streamlit app for Predictive Maintenance of Turbofan Engines

This app allows users to interact with the trained XGBoost model
for predicting Remaining Useful Life (RUL) of aircraft engines.

Optimizations:
- Cached data loading and feature computation
- Precomputed per-engine, per-cycle predictions
- Minimal file I/O with injected artifacts
- Progress indicators during cache warm-up
- Performance metrics tracking
"""
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import streamlit as st
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import textwrap
from typing import Tuple, Dict, Any, Optional

# Import shared feature engineering utilities
from feature_engineering import (
    prepare_features_for_cycle, 
    WINDOW_SIZE
)

# Set page config
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
CACHE_TTL = 3600  # Cache TTL in seconds (1 hour)

# Key sensor columns based on feature importance
KEY_SENSORS = [
    'sensor_14', 'sensor_09', 'sensor_11', 'sensor_13', 
    'sensor_15', 'sensor_04', 'sensor_12', 'sensor_02'
]

# --------------------------------------------------
# CACHING LAYER - Heavy operations cached here
# --------------------------------------------------

@st.cache_resource(ttl=CACHE_TTL)
def load_model_artifacts() -> Tuple[xgb.Booster, MinMaxScaler, list, dict]:
    """
    Load the trained XGBoost model and related artifacts.
    Cached at resource level since these are stateful objects.
    
    Returns:
        Tuple of (model, scaler, feature_names, feature_importance)
    """
    try:
        with st.spinner("Loading model artifacts..."):
            # Load model
            model = xgb.Booster()
            model.load_model(str(MODEL_DIR / "xgboost_model.json"))
            
            # Load scaler
            scaler = joblib.load(MODEL_DIR / "scaler.pkl")
            
            # Load feature names
            with open(MODEL_DIR / "feature_names.json", 'r') as f:
                feature_names = json.load(f)
            
            # Ensure feature_names is a list
            if not isinstance(feature_names, list):
                feature_names = list(feature_names)
            
            # Load feature importance
            try:
                with open(MODEL_DIR / "feature_importance.json", 'r') as f:
                    feature_importance = json.load(f)
            except FileNotFoundError:
                # Fallback to model's get_score if file doesn't exist
                feature_importance = model.get_score(importance_type='weight')
                
            return model, scaler, feature_names, feature_importance
            
    except Exception as e:
        st.error(f"❌ Error loading model artifacts: {e}")
        st.stop()


@st.cache_data(ttl=CACHE_TTL)
def load_test_data() -> pd.DataFrame:
    """
    Load the processed test data and ground truth RUL.
    Cached with TTL to allow periodic refresh.
    
    Cache key depends on: dataset location (implicit in function body)
    
    Returns:
        DataFrame with test data including true_rul column
    """
    try:
        with st.spinner("Loading test data..."):
            # Load test data
            test_df = pd.read_csv(DATA_DIR / "test_processed.csv")
            
            # Ensure all necessary columns are present
            expected_cols = [
                'unit_id', 'time_in_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3',
                'sensor_01', 'sensor_02', 'sensor_03', 'sensor_04', 'sensor_05',
                'sensor_06', 'sensor_07', 'sensor_08', 'sensor_09', 'sensor_10',
                'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
                'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
                'sensor_21'
            ]
            
            # Add missing columns with 0 if they don't exist
            for col in expected_cols:
                if col not in test_df.columns and col != 'unit_id' and col != 'time_in_cycles':
                    test_df[col] = 0
            
            # Ensure columns are in the correct order
            test_df = test_df[expected_cols].copy()
            
            # Load ground truth RUL
            with open(DATA_DIR.parent / "RUL_FD001.txt", 'r') as f:
                true_rul = [int(line.strip()) for line in f]
            
            # Add true RUL to test data
            test_df['true_rul'] = 0
            for unit_id in test_df['unit_id'].unique():
                test_df.loc[test_df['unit_id'] == unit_id, 'true_rul'] = true_rul[unit_id - 1]
                
            return test_df
            
    except Exception as e:
        st.error(f"❌ Error loading test data: {e}")
        st.stop()


@st.cache_data(ttl=CACHE_TTL)
def precompute_all_features(
    test_df: pd.DataFrame,
    _scaler: MinMaxScaler,
    feature_names: list,
    window: int = WINDOW_SIZE
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Precompute scaled feature matrices for all engine-cycle combinations.
    
    This eliminates repeated rolling calculations and file I/O on every interaction.
    Uses leading underscore for _scaler to prevent hashing of the scaler object.
    
    Cache key depends on: test_df content, feature_names, window size
    
    Args:
        test_df: Test dataset with all engine data
        _scaler: Fitted MinMaxScaler (not hashed due to underscore prefix)
        feature_names: Expected feature names in correct order
        window: Rolling window size
    
    Returns:
        Dict mapping (unit_id, cycle) -> scaled feature array
    """
    feature_cache = {}
    
    # Get unique engines
    engine_ids = sorted(test_df['unit_id'].unique())
    
    # Create progress bar
    progress_text = "⚙️ Precomputing features for all engine-cycle combinations..."
    progress_bar = st.progress(0, text=progress_text)
    
    start_time = time.time()
    total_combinations = 0
    
    try:
        for idx, unit_id in enumerate(engine_ids):
            # Get data for this engine
            engine_data = test_df[test_df['unit_id'] == unit_id].copy()
            max_cycle = engine_data['time_in_cycles'].max()
            
            # Precompute features for each cycle
            for cycle in range(1, int(max_cycle) + 1):
                features, _ = prepare_features_for_cycle(
                    engine_data, cycle, feature_names, window
                )
                
                if features is not None:
                    # Scale features
                    scaled = _scaler.transform(features)
                    feature_cache[(unit_id, cycle)] = scaled
                    total_combinations += 1
            
            # Update progress
            progress = (idx + 1) / len(engine_ids)
            progress_bar.progress(
                progress, 
                text=f"{progress_text} ({idx + 1}/{len(engine_ids)} engines)"
            )
        
        elapsed = time.time() - start_time
        progress_bar.empty()
        
        # Log metrics
        st.toast(
            f"✅ Precomputed {total_combinations} feature matrices in {elapsed:.2f}s",
            icon="⚡"
        )
        
        return feature_cache
        
    except Exception as e:
        progress_bar.empty()
        st.error(f"❌ Error precomputing features: {e}")
        st.stop()


@st.cache_data(ttl=CACHE_TTL)
def precompute_all_predictions(
    feature_cache: Dict[Tuple[int, int], np.ndarray],
    _model: xgb.Booster,
    feature_names: list
) -> Dict[Tuple[int, int], float]:
    """
    Precompute predictions for all precomputed features.
    
    Cache key depends on: feature_cache content, feature_names
    
    Args:
        feature_cache: Dictionary of precomputed scaled features
        _model: Trained XGBoost model (not hashed due to underscore prefix)
        feature_names: Feature names for DMatrix construction
    
    Returns:
        Dict mapping (unit_id, cycle) -> predicted RUL
    """
    prediction_cache = {}
    
    with st.spinner("🔮 Computing predictions for all combinations..."):
        start_time = time.time()
        
        for (unit_id, cycle), features in feature_cache.items():
            dmatrix = xgb.DMatrix(features, feature_names=feature_names)
            pred = float(_model.predict(dmatrix)[0])
            prediction_cache[(unit_id, cycle)] = pred
        
        elapsed = time.time() - start_time
        st.toast(
            f"✅ Precomputed {len(prediction_cache)} predictions in {elapsed:.2f}s",
            icon="🎯"
        )
    
    return prediction_cache


@st.cache_data(ttl=CACHE_TTL)
def compute_benchmarks(
    test_df: pd.DataFrame,
    prediction_cache: Dict[Tuple[int, int], float]
) -> Optional[Dict[str, float]]:
    """
    Compute benchmark metrics on the test set (last cycle per engine).
    
    Cache key depends on: test_df content, prediction_cache content
    
    Args:
        test_df: Test dataset
        prediction_cache: Precomputed predictions
    
    Returns:
        Dictionary with RMSE, MAE, and accuracy metrics
    """
    try:
        preds, trues = [], []
        
        for unit_id in test_df['unit_id'].unique():
            engine_data = test_df[test_df['unit_id'] == unit_id]
            last_cycle = int(engine_data['time_in_cycles'].max())
            
            # Get precomputed prediction
            if (unit_id, last_cycle) in prediction_cache:
                pred = prediction_cache[(unit_id, last_cycle)]
                true_val = float(
                    engine_data[engine_data['time_in_cycles'] == last_cycle]['true_rul'].values[0]
                )
                preds.append(pred)
                trues.append(true_val)
        
        if not preds:
            return None
        
        rmse = root_mean_squared_error(trues, preds)
        mae = mean_absolute_error(trues, preds)
        within_30 = np.mean(np.abs(np.array(preds) - np.array(trues)) <= 30) * 100
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'Accuracy (%)': within_30
        }
        
    except Exception as e:
        st.error(f"⚠️ Error computing benchmarks: {e}")
        return None


# --------------------------------------------------
# VISUALIZATION FUNCTIONS
# --------------------------------------------------

def plot_sensor_trends(engine_data: pd.DataFrame, current_cycle: int) -> go.Figure:
    """Plot sensor trends for the selected engine."""
    fig = go.Figure()
    
    # Add vertical line for current cycle
    fig.add_vline(
        x=current_cycle, 
        line_dash="dash", 
        line_color="red", 
        annotation_text=f"Current Cycle: {current_cycle}", 
        annotation_position="top right"
    )
    
    # Plot each key sensor
    for sensor in KEY_SENSORS:
        if sensor in engine_data.columns:
            fig.add_trace(go.Scatter(
                x=engine_data['time_in_cycles'],
                y=engine_data[sensor],
                mode='lines',
                name=sensor,
                opacity=0.7
            ))
    
    # Update layout
    fig.update_layout(
        title="Sensor Trends Over Time",
        xaxis_title="Time in Cycles",
        yaxis_title="Sensor Value",
        legend_title="Sensors",
        hovermode="x",
        height=500
    )
    
    return fig


def create_gauge_chart(predicted_rul: float) -> go.Figure:
    """Create a gauge chart for predicted RUL."""
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_rul,
        title={'text': "Predicted RUL (cycles)"},
        gauge={
            'axis': {'range': [0, 125]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "#ff4d4d"},
                {'range': [30, 100], 'color': "#ffa500"},
                {'range': [100, 125], 'color': "#2ecc71"}
            ]
        }
    ))
    return gauge_fig


def plot_feature_importance(feature_importance: dict, top_n: int = 10) -> go.Figure:
    """Plot feature importance bar chart."""
    # Convert to DataFrame and sort
    importance_df = pd.DataFrame({
        'Feature': list(feature_importance.keys()),
        'Importance': list(feature_importance.values())
    }).sort_values('Importance', ascending=False).head(top_n)
    
    # Create bar chart
    fig = px.bar(
        importance_df, 
        x='Importance', 
        y='Feature',
        orientation='h',
        title=f'Top {top_n} Most Important Features',
        labels={'Importance': 'Importance Score', 'Feature': 'Feature'}
    )
    return fig


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():
    """Main Streamlit app function."""
    st.title("✈️ Predictive Maintenance Dashboard")
    st.caption("Stay ahead of unscheduled maintenance by predicting when each engine will need service.")
    
    # Track interaction latency
    interaction_start = time.time()
    
    # Load model artifacts (cached)
    model, scaler, feature_names, feature_importance = load_model_artifacts()
    
    # Load test data (cached)
    test_df = load_test_data()
    
    # Precompute all features (cached) - this is the heavy operation
    feature_cache = precompute_all_features(
        test_df, 
        scaler, 
        feature_names, 
        WINDOW_SIZE
    )
    
    # Precompute all predictions (cached)
    prediction_cache = precompute_all_predictions(
        feature_cache,
        model,
        feature_names
    )
    
    # Guard against cache misses
    if not feature_cache or not prediction_cache:
        st.error("❌ Cache initialization failed. Please refresh the page.")
        st.stop()
    
    # Compute and display benchmark metrics
    benchmarks = compute_benchmarks(test_df, prediction_cache)
    if benchmarks:
        col_b1, col_b2, col_b3 = st.columns(3)
        col_b1.metric("Model RMSE", f"{benchmarks['RMSE']:.1f} cycles")
        col_b2.metric("Avg. Abs Error", f"{benchmarks['MAE']:.1f} cycles")
        col_b3.metric("Predictions within ±30 cycles", f"{benchmarks['Accuracy (%)']:.0f}%")
    
    with st.expander("ℹ️  What do these numbers mean?", expanded=False):
        st.markdown(textwrap.dedent("""
        **How we benchmark the model**

        * **RMSE (Root Mean Squared Error):** Think of this as the typical distance between our predictions and reality. Lower is better.
        * **Average Absolute Error:** On average, how many cycles are we off? Again, lower is better.
        * **Predictions within ±30 cycles:** The percentage of engines where our estimate is close (within 30 cycles) to the true value. Higher is better.
        
        These quick stats help you trust that the model is performing reliably on unseen engines.
        """))
    
    # Sidebar for user inputs
    st.sidebar.header("1️⃣  Choose an Engine")
    
    # Get unique engine IDs
    engine_ids = sorted(test_df['unit_id'].unique())
    selected_engine = st.sidebar.selectbox("Select Engine ID", engine_ids)
    
    # Get max cycle for selected engine
    engine_data = test_df[test_df['unit_id'] == selected_engine].copy()
    max_cycle = engine_data['time_in_cycles'].max()
    
    # Slider for cycle selection
    current_cycle = st.sidebar.slider(
        "2️⃣  Select Current Cycle",
        min_value=1,
        max_value=int(max_cycle),
        value=min(50, int(max_cycle)),
        step=1,
        help="Drag to the right as the engine ages."
    )
    
    # Retrieve precomputed prediction (instant lookup!)
    cache_key = (selected_engine, current_cycle)
    
    if cache_key not in prediction_cache:
        st.error(f"⚠️ No prediction available for Engine {selected_engine}, Cycle {current_cycle}")
        return
    
    # Get prediction and features from cache
    predicted_rul = prediction_cache[cache_key]
    scaled_features = feature_cache[cache_key]
    
    # Get raw features for display
    _, raw_features = prepare_features_for_cycle(
        engine_data, current_cycle, feature_names, WINDOW_SIZE
    )
    
    # Get true RUL
    true_rul = engine_data[engine_data['time_in_cycles'] == current_cycle]['true_rul'].values[0]
    error = abs(predicted_rul - true_rul)
    
    # Calculate interaction latency
    interaction_time = (time.time() - interaction_start) * 1000  # Convert to ms
    
    # Display latency metric in sidebar (for monitoring)
    if interaction_time > 500:
        st.sidebar.warning(f"⚠️ Response time: {interaction_time:.0f}ms")
    else:
        st.sidebar.success(f"⚡ Response time: {interaction_time:.0f}ms")
    
    # Display gauge and metrics
    gauge_fig = create_gauge_chart(predicted_rul)
    col1, col2 = st.columns([1, 1])
    col1.plotly_chart(gauge_fig, use_container_width=True)
    with col2:
        st.metric("True RUL", f"{true_rul} cycles")
        st.metric("Absolute Error", f"{error:.1f} cycles")
    
    # Health status indicator
    if predicted_rul > 100:
        status = "🟢 Healthy"
        status_color = "green"
    elif predicted_rul > 30:
        status = "🟡 Warning"
        status_color = "orange"
    else:
        status = "🔴 Critical"
        status_color = "red"
        
    st.markdown(
        f"### Engine Status: <span style='color:{status_color}'>{status}</span>", 
        unsafe_allow_html=True
    )
    
    # Plot sensor trends
    st.plotly_chart(plot_sensor_trends(engine_data, current_cycle), use_container_width=True)
    
    # Show feature importance
    st.subheader("Feature Importance for This Prediction")
    st.plotly_chart(plot_feature_importance(feature_importance, top_n=10), use_container_width=True)
    
    # Show raw data for the current cycle
    if st.checkbox("Show Raw Data for Current Cycle"):
        st.subheader("Current Sensor Readings")
        if raw_features is not None:
            st.dataframe(
                raw_features.T.rename(columns={0: 'Value'}).style.format("{:.4f}"), 
                use_container_width=True
            )
    
    # Add some styling
    st.sidebar.markdown("---")
    st.sidebar.info(
        """
        **How to use:**
        
        1. Select an engine ID from the dropdown
        2. Use the slider to select the current cycle
        3. View the predicted RUL and sensor trends
        
        **Status Indicators:**
        - 🟢 Healthy: RUL > 100 cycles
        - 🟡 Warning: 30 < RUL ≤ 100 cycles
        - 🔴 Critical: RUL ≤ 30 cycles
        
        **Performance:**
        - All features are precomputed and cached
        - Response time target: <500ms
        - Cache TTL: 1 hour
        """
    )


if __name__ == "__main__":
    main()
