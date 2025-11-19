"""
Shared feature engineering utilities for predictive maintenance.

This module provides reusable feature engineering functions used by both
training and inference pipelines to ensure consistency.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Optional

# Constants
WINDOW_SIZE = 5  # Number of cycles to include in rolling window
FEATURES_TO_SCALE = [
    'op_setting_1', 'op_setting_2',
    'sensor_02', 'sensor_03', 'sensor_04', 'sensor_05',
    'sensor_06', 'sensor_07', 'sensor_08', 'sensor_09',
    'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14',
    'sensor_15', 'sensor_16', 'sensor_17', 'sensor_20', 'sensor_21'
]


def compute_rolling_features(
    data: pd.DataFrame,
    window: int = WINDOW_SIZE,
    features_to_roll: list = None
) -> pd.DataFrame:
    """
    Compute rolling window statistics (mean, std) for sensor readings.
    
    Args:
        data: DataFrame with time-series sensor data, must contain 'time_in_cycles'
        window: Size of the rolling window
        features_to_roll: List of column names to compute rolling stats for.
                         Defaults to FEATURES_TO_SCALE if None.
    
    Returns:
        DataFrame with original data plus rolling_mean and rolling_std columns
    """
    if features_to_roll is None:
        features_to_roll = FEATURES_TO_SCALE
    
    # Make a copy to avoid modifying the original
    result = data.copy()
    
    # Ensure data is sorted by time
    if 'time_in_cycles' in result.columns:
        result = result.sort_values('time_in_cycles')
    
    # Compute rolling statistics for each feature
    for col in features_to_roll:
        if col not in result.columns:
            continue
        
        # Rolling mean
        result[f'{col}_rolling_mean'] = result[col].rolling(
            window=window, min_periods=1
        ).mean()
        
        # Rolling standard deviation (fill NaN with 0 for first window)
        result[f'{col}_rolling_std'] = result[col].rolling(
            window=window, min_periods=1
        ).std().fillna(0)
    
    return result


def create_rolling_features_by_unit(
    df: pd.DataFrame,
    y: Optional[pd.Series] = None,
    window: int = WINDOW_SIZE
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Create rolling window features for each engine unit separately.
    
    This function is used during training to process the entire dataset.
    It handles multiple units and properly aligns the target variable.
    
    Args:
        df: Input DataFrame with sensor readings, must contain 'unit_id' and 'time_in_cycles'
        y: Optional target series to keep aligned with features
        window: Size of the rolling window
        
    Returns:
        Tuple of (features_df, y_aligned) where y_aligned is None if y was None
    """
    # Make copies to avoid SettingWithCopyWarning
    df = df.copy()
    if y is not None:
        y = y.copy()
    
    # Only keep columns we need for rolling features
    rolling_cols = ['unit_id', 'time_in_cycles'] + [
        col for col in FEATURES_TO_SCALE if col in df.columns
    ]
    df = df[rolling_cols].copy()
    
    # Sort by unit_id and time_in_cycles to ensure proper rolling
    sort_cols = ['unit_id', 'time_in_cycles']
    df = df.sort_values(sort_cols)
    
    # Initialize lists to store results
    results = []
    y_results = [] if y is not None else None
    
    # Process each engine separately
    for unit_id in df['unit_id'].unique():
        # Get the group for this unit
        group = df[df['unit_id'] == unit_id].copy()
        
        # Get the corresponding y values if provided
        if y is not None:
            y_group = y[df['unit_id'] == unit_id].iloc[window-1:].copy()
        
        # Calculate rolling statistics for each sensor
        group = compute_rolling_features(group, window, FEATURES_TO_SCALE)
        
        # Remove the first (window-1) rows that don't have full window
        group = group.iloc[window-1:]
        results.append(group)
        
        # Store the aligned y values
        if y is not None:
            y_results.append(y_group)
    
    # Combine all engines
    result_df = pd.concat(results)
    
    # Combine y values if they were provided
    y_aligned = pd.concat(y_results) if y_results is not None else None
    
    # Sort the final dataframes
    result_df = result_df.sort_values(sort_cols)
    if y_aligned is not None:
        y_aligned = y_aligned.sort_index()
    
    return result_df, y_aligned


def prepare_features_for_cycle(
    engine_data: pd.DataFrame,
    current_cycle: int,
    feature_names: list,
    window: int = WINDOW_SIZE
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Prepare features for prediction at a specific cycle.
    
    This function is used during inference to prepare features for a single
    engine at a specific time cycle.
    
    Args:
        engine_data: DataFrame with all historical data for one engine
        current_cycle: The cycle number to prepare features for
        feature_names: Expected feature names (in correct order) from training
        window: Size of the rolling window
    
    Returns:
        Tuple of (features_df, raw_features) where:
        - features_df: Features in correct order, ready for scaling/prediction
        - raw_features: Unprocessed features for display purposes
        Returns (None, None) if data is insufficient
    """
    # Get historical data up to the current cycle
    history = engine_data[engine_data['time_in_cycles'] <= current_cycle].copy()
    
    if history.empty:
        return None, None
    
    # Get all numeric columns except the target and ID columns
    numeric_cols = history.select_dtypes(include=['number']).columns.tolist()
    numeric_cols = [
        col for col in numeric_cols 
        if col not in ['unit_id', 'time_in_cycles', 'true_rul', 'RUL']
    ]
    
    # Calculate rolling statistics
    history = compute_rolling_features(history, window, numeric_cols)
    
    # Get the most recent row (current cycle)
    current_features = history.iloc[[-1]].copy()
    
    # Drop non-feature columns
    current_features = current_features.drop(
        columns=['unit_id', 'time_in_cycles', 'true_rul', 'RUL'], 
        errors='ignore'
    )
    
    # Ensure all expected columns exist; add any missing with zero
    for col in feature_names:
        if col not in current_features.columns:
            current_features[col] = 0
    
    # Keep only expected columns and preserve their order
    current_features = current_features[feature_names]
    
    return current_features, current_features.copy()
