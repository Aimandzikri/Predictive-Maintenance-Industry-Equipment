"""
Vectorized feature engineering module for predictive maintenance.

Uses pandas groupby/rolling operations to compute rolling statistics
efficiently without per-sensor/unit loops.
"""
import logging
import time
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import psutil
import os

logger = logging.getLogger(__name__)


def get_memory_usage_mb() -> float:
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_numeric_features(df: pd.DataFrame, exclude_cols: List[str] = None) -> List[str]:
    """
    Extract numeric feature columns from DataFrame, excluding specified columns.
    
    Args:
        df: Input DataFrame
        exclude_cols: Columns to exclude (e.g., ['unit_id', 'time_in_cycles', 'RUL'])
        
    Returns:
        List of numeric column names
    """
    if exclude_cols is None:
        exclude_cols = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col not in exclude_cols]


def compute_rolling_features(
    df: pd.DataFrame,
    window: int = 5,
    aggregations: List[str] = None,
    group_col: str = 'unit_id'
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute rolling window features using vectorized groupby/rolling operations.
    
    This function efficiently computes rolling statistics for all numeric features
    across all groups (units) in a single pass, avoiding per-sensor/unit loops.
    
    Args:
        df: Input DataFrame with 'unit_id' and sensor/operating setting columns
        window: Size of the rolling window in cycles
        aggregations: List of aggregation functions (mean, std, min, max, etc.)
        group_col: Column name for grouping (default: 'unit_id')
        
    Returns:
        Tuple of (features_df, feature_names) where:
        - features_df: DataFrame with original and rolling features
        - feature_names: List of all feature column names in deterministic order
    """
    if aggregations is None:
        aggregations = ['mean', 'std']
    
    start_time = time.time()
    start_mem = get_memory_usage_mb()
    
    logger.info(f"Computing rolling features (window={window}, aggregations={aggregations})...")
    
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Ensure sorting for proper rolling window calculations
    sort_cols = [group_col, 'time_in_cycles']
    if sort_cols[0] in df.columns and sort_cols[1] in df.columns:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    
    # Get numeric features to compute rolling stats for
    exclude = [group_col, 'time_in_cycles', 'RUL']
    numeric_features = get_numeric_features(df, exclude_cols=exclude)
    
    logger.info(f"Found {len(numeric_features)} numeric features for rolling computation")
    
    # Use groupby + rolling to compute all statistics at once
    grouped = df.groupby(group_col, sort=False)
    
    # Store rolling features in a dictionary for each aggregation
    rolling_features_dict = {}
    
    for agg in aggregations:
        logger.debug(f"Computing {agg} for {len(numeric_features)} features...")
        
        if agg == 'mean':
            # Vectorized mean: compute for all columns at once
            rolling_mean = grouped[numeric_features].rolling(
                window=window, min_periods=1
            ).mean()
            # Reset index to align with original dataframe
            rolling_mean = rolling_mean.reset_index(level=group_col, drop=True)
            
            # Rename columns
            for col in numeric_features:
                rolling_features_dict[f'{col}_rolling_mean'] = rolling_mean[col]
        
        elif agg == 'std':
            # Vectorized std: compute for all columns at once
            rolling_std = grouped[numeric_features].rolling(
                window=window, min_periods=1
            ).std()
            # Reset index to align with original dataframe
            rolling_std = rolling_std.reset_index(level=group_col, drop=True)
            rolling_std = rolling_std.fillna(0)
            
            # Rename columns
            for col in numeric_features:
                rolling_features_dict[f'{col}_rolling_std'] = rolling_std[col]
        
        elif agg == 'min':
            rolling_min = grouped[numeric_features].rolling(
                window=window, min_periods=1
            ).min()
            rolling_min = rolling_min.reset_index(level=group_col, drop=True)
            
            for col in numeric_features:
                rolling_features_dict[f'{col}_rolling_min'] = rolling_min[col]
        
        elif agg == 'max':
            rolling_max = grouped[numeric_features].rolling(
                window=window, min_periods=1
            ).max()
            rolling_max = rolling_max.reset_index(level=group_col, drop=True)
            
            for col in numeric_features:
                rolling_features_dict[f'{col}_rolling_max'] = rolling_max[col]
        
        elif agg == 'trend':
            # Compute trend (slope) over the window
            def compute_trend(x):
                if len(x) < 2:
                    return 0.0
                # Simple linear regression slope
                indices = np.arange(len(x))
                if np.std(indices) == 0:
                    return 0.0
                slope = np.polyfit(indices, x, 1)[0]
                return slope
            
            rolling_trend = grouped[numeric_features].rolling(
                window=window, min_periods=1
            ).apply(compute_trend, raw=False)
            rolling_trend = rolling_trend.reset_index(level=group_col, drop=True)
            rolling_trend = rolling_trend.fillna(0)
            
            for col in numeric_features:
                rolling_features_dict[f'{col}_rolling_trend'] = rolling_trend[col]
    
    # Add all rolling features to the dataframe
    for col_name, col_data in rolling_features_dict.items():
        df[col_name] = col_data
    
    # Build deterministic feature list
    # Order: identifiers, base features, rolling features
    base_features = [group_col, 'time_in_cycles'] + numeric_features
    
    # Build rolling feature names in deterministic order
    rolling_feature_names = []
    for col in numeric_features:
        for agg in aggregations:
            rolling_feature_names.append(f'{col}_rolling_{agg}')
    
    feature_names = base_features + rolling_feature_names
    
    # Ensure all features are in the dataframe
    features_present = [col for col in feature_names if col in df.columns]
    
    logger.info(f"Generated {len(features_present)} total features")
    
    # Downcast to float32 where safe for memory efficiency
    for col in df.columns:
        if col in features_present and df[col].dtype == 'float64':
            # Check if values fit in float32 range
            col_min = df[col].min()
            col_max = df[col].max()
            # float32 can safely represent values in a huge range
            # We only skip if there are NaNs that might cause issues
            if not df[col].isna().any():
                df[col] = df[col].astype('float32')
    
    # Log performance metrics
    elapsed_time = time.time() - start_time
    end_mem = get_memory_usage_mb()
    mem_delta = end_mem - start_mem
    
    logger.info(f"Feature computation completed in {elapsed_time:.2f}s")
    logger.info(f"Memory usage: {start_mem:.2f} MB -> {end_mem:.2f} MB (delta: {mem_delta:+.2f} MB)")
    logger.info(f"Result dataframe shape: {df.shape}")
    
    return df, features_present


def create_training_features(
    df: pd.DataFrame,
    y: Optional[pd.Series] = None,
    window: int = 5,
    aggregations: List[str] = None,
    remove_incomplete_windows: bool = True,
    group_col: str = 'unit_id'
) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str]]:
    """
    Create training features with proper alignment of target values.
    
    This function computes rolling features and removes rows that don't have
    complete windows, ensuring target values are properly aligned.
    
    Args:
        df: Input DataFrame with sensor readings and identifier columns
        y: Optional target Series to keep aligned with features
        window: Size of the rolling window
        aggregations: List of aggregation functions
        remove_incomplete_windows: If True, remove rows from first (window-1) cycles
        group_col: Column name for grouping
        
    Returns:
        Tuple of (features_df, y_aligned, feature_names) where:
        - features_df: DataFrame with features (including identifiers)
        - y_aligned: Aligned target Series or None
        - feature_names: List of all feature column names in order
    """
    if aggregations is None:
        aggregations = ['mean', 'std']
    
    logger.info("Creating training features with window alignment...")
    
    # Make copies and reset indices for clean alignment
    df = df.copy().reset_index(drop=True)
    if y is not None:
        y = y.copy().reset_index(drop=True)
    
    # Compute rolling features
    features_df, feature_names = compute_rolling_features(
        df=df,
        window=window,
        aggregations=aggregations,
        group_col=group_col
    )
    
    # Remove incomplete windows if requested
    if remove_incomplete_windows:
        logger.info(f"Removing first {window-1} cycles per unit for incomplete windows...")
        
        # Track row positions to keep
        keep_pos = []
        for unit_id in features_df[group_col].unique():
            unit_mask = features_df[group_col] == unit_id
            unit_pos = np.where(unit_mask)[0].tolist()
            # Keep only positions starting from (window-1)
            keep_pos.extend(unit_pos[window-1:])
        
        # Sort positions to maintain order
        keep_pos = sorted(keep_pos)
        
        features_df = features_df.iloc[keep_pos].reset_index(drop=True)
        
        if y is not None:
            y_aligned = y.iloc[keep_pos].reset_index(drop=True)
        else:
            y_aligned = None
    else:
        y_aligned = y.copy() if y is not None else None
        features_df = features_df.reset_index(drop=True)
    
    # Sort by group and time for consistency
    if group_col in features_df.columns and 'time_in_cycles' in features_df.columns:
        # Use pandas sort_values which handles multi-column sorting properly
        sorted_df = features_df.sort_values([group_col, 'time_in_cycles'])
        sort_idx = sorted_df.index.tolist()
        
        features_df = features_df.iloc[sort_idx].reset_index(drop=True)
        if y_aligned is not None:
            y_aligned = y_aligned.iloc[sort_idx].reset_index(drop=True)
    
    logger.info(f"Final features shape: {features_df.shape}")
    if y_aligned is not None:
        logger.info(f"Final target shape: {y_aligned.shape}")
    
    return features_df, y_aligned, feature_names


def prepare_inference_features(
    engine_data: pd.DataFrame,
    current_cycle: int,
    window: int = 5,
    aggregations: List[str] = None,
    expected_feature_names: List[str] = None,
    group_col: str = 'unit_id'
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Prepare features for inference/prediction on a specific cycle.
    
    Computes rolling features for historical data up to the current cycle
    and extracts features for the specified cycle.
    
    Args:
        engine_data: DataFrame with historical data for a single engine
        current_cycle: The cycle to make a prediction for
        window: Size of the rolling window (must match training)
        aggregations: List of aggregation functions (must match training)
        expected_feature_names: Expected feature names from training
        group_col: Column name for grouping
        
    Returns:
        Tuple of (features_df, feature_names) for the current cycle
    """
    if aggregations is None:
        aggregations = ['mean', 'std']
    
    # Get data up to and including the current cycle
    history = engine_data[engine_data['time_in_cycles'] <= current_cycle].copy()
    
    if history.empty:
        logger.warning(f"No data available up to cycle {current_cycle}")
        return None, None
    
    # Compute rolling features on historical data
    features_df, feature_names = compute_rolling_features(
        df=history,
        window=window,
        aggregations=aggregations,
        group_col=group_col
    )
    
    # Get the row for the current cycle
    current_row = features_df[features_df['time_in_cycles'] == current_cycle]
    
    if current_row.empty:
        logger.warning(f"No data found for cycle {current_cycle}")
        return None, None
    
    # Use the last row (most recent cycle data)
    current_row = current_row.iloc[[-1]].copy()
    
    # If expected feature names provided, ensure compatibility
    if expected_feature_names:
        # Keep only expected features
        cols_to_keep = [col for col in expected_feature_names if col in current_row.columns]
        current_row = current_row[cols_to_keep].copy()
        feature_names = cols_to_keep
    
    return current_row, feature_names
