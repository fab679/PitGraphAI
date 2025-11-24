"""Feature engineering functions for race data.

This module provides functions to compute derived features from raw lap data,
including lap deltas, tire age, pit stop detection, and performance metrics.
"""

import logging
from typing import Optional, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def compute_lap_delta(lap_df: pd.DataFrame) -> pd.DataFrame:
    """Compute lap_delta (time difference from previous lap) for each car.
    
    Calculates the difference between current lap time and previous lap time
    for each car. The first lap for each car will have NaN delta.
    
    Args:
        lap_df: DataFrame with columns: car_number, lap_number, lap_seconds
        
    Returns:
        DataFrame with added 'lap_delta' column
        
    Example:
        >>> df = compute_lap_delta(lap_df)
        >>> print(df[['car_number', 'lap_number', 'lap_seconds', 'lap_delta']])
    """
    logger.info("Computing lap deltas...")
    
    df = lap_df.copy()
    
    # Ensure data is sorted by car and lap number
    df = df.sort_values(['car_number', 'lap_number'])
    
    # Compute difference from previous lap within each car group
    df['lap_delta'] = df.groupby('car_number')['lap_seconds'].diff()
    
    # Log statistics
    valid_deltas = df['lap_delta'].dropna()
    if len(valid_deltas) > 0:
        logger.info(
            f"Computed {len(valid_deltas)} lap deltas: "
            f"mean={valid_deltas.mean():.3f}s, "
            f"std={valid_deltas.std():.3f}s"
        )
    
    return df


def detect_pit_stops(
    lap_df: pd.DataFrame,
    threshold_seconds: float = 20.0,
    use_percentile: bool = True,
    percentile: float = 95.0
) -> pd.DataFrame:
    """Detect pit stops from lap time anomalies.
    
    Identifies pit stops by detecting laps that are significantly slower
    than normal. Uses either a fixed threshold or a percentile-based
    threshold relative to each car's typical lap times.
    
    Args:
        lap_df: DataFrame with columns: car_number, lap_number, lap_seconds
        threshold_seconds: Fixed threshold above mean lap time (default: 20s)
        use_percentile: If True, use percentile-based detection (default: True)
        percentile: Percentile threshold for pit detection (default: 95.0)
        
    Returns:
        DataFrame with added columns:
            - 'pit_detected': Boolean flag for pit stop
            - 'pit_threshold': Threshold used for detection
            
    Example:
        >>> df = detect_pit_stops(lap_df)
        >>> print(f"Detected {df['pit_detected'].sum()} pit stops")
    """
    logger.info("Detecting pit stops from lap time anomalies...")
    
    df = lap_df.copy()
    
    if use_percentile:
        # Use percentile-based threshold for each car
        logger.debug(f"Using {percentile}th percentile threshold")
        
        # Calculate threshold for each car
        car_thresholds = df.groupby('car_number')['lap_seconds'].quantile(
            percentile / 100.0
        ).to_dict()
        
        df['pit_threshold'] = df['car_number'].map(car_thresholds)
        df['pit_detected'] = df['lap_seconds'] > df['pit_threshold']
        
    else:
        # Use fixed threshold above mean
        logger.debug(f"Using fixed threshold: mean + {threshold_seconds}s")
        
        # Calculate mean lap time for each car
        car_means = df.groupby('car_number')['lap_seconds'].mean().to_dict()
        
        df['pit_threshold'] = df['car_number'].map(car_means) + threshold_seconds
        df['pit_detected'] = df['lap_seconds'] > df['pit_threshold']
    
    # Count pit stops
    pit_count = df['pit_detected'].sum()
    cars_with_pits = df[df['pit_detected']]['car_number'].nunique()
    
    logger.info(
        f"Detected {pit_count} pit stops across {cars_with_pits} cars "
        f"(avg {pit_count/cars_with_pits:.1f} pits per car)"
    )
    
    # Log some examples
    if pit_count > 0:
        pit_examples = df[df['pit_detected']].head(3)
        logger.debug(
            f"Example pit stops:\n{pit_examples[['car_number', 'lap_number', 'lap_seconds', 'pit_threshold']]}"
        )
    
    return df


def compute_tire_age(lap_df: pd.DataFrame) -> pd.DataFrame:
    """Compute tire_age (laps since last pit stop) for each car.
    
    Calculates the number of laps completed since the last pit stop.
    Requires 'pit_detected' column from detect_pit_stops().
    
    Args:
        lap_df: DataFrame with columns: car_number, lap_number, pit_detected
        
    Returns:
        DataFrame with added 'tire_age' column
        
    Raises:
        ValueError: If 'pit_detected' column is missing
        
    Example:
        >>> df = detect_pit_stops(lap_df)
        >>> df = compute_tire_age(df)
        >>> print(df[['car_number', 'lap_number', 'tire_age']])
    """
    logger.info("Computing tire age...")
    
    if 'pit_detected' not in lap_df.columns:
        raise ValueError(
            "DataFrame must have 'pit_detected' column. "
            "Run detect_pit_stops() first."
        )
    
    df = lap_df.copy()
    
    # Ensure data is sorted
    df = df.sort_values(['car_number', 'lap_number'])
    
    # Initialize tire age counter
    df['tire_age'] = 0
    
    # For each car, compute cumulative laps since last pit
    for car_number in df['car_number'].unique():
        car_mask = df['car_number'] == car_number
        car_data = df[car_mask].copy()
        
        # Start with age 0
        tire_age = []
        current_age = 0
        
        for idx, row in car_data.iterrows():
            if row['pit_detected']:
                # Reset tire age after pit stop
                tire_age.append(0)
                current_age = 0
            else:
                # Increment tire age
                tire_age.append(current_age)
                current_age += 1
        
        df.loc[car_mask, 'tire_age'] = tire_age
    
    # Log statistics
    max_tire_age = df['tire_age'].max()
    avg_tire_age = df['tire_age'].mean()
    
    logger.info(
        f"Computed tire age: max={max_tire_age} laps, "
        f"mean={avg_tire_age:.1f} laps"
    )
    
    return df


def compute_post_pit_gain(lap_df: pd.DataFrame, lookback_laps: int = 3) -> pd.DataFrame:
    """Compute post_pit_gain (performance improvement after pit stop).
    
    Calculates the performance gain after a pit stop by comparing
    lap times before and after the pit. A positive gain indicates
    the pit stop was beneficial.
    
    Args:
        lap_df: DataFrame with columns: car_number, lap_number, lap_seconds, pit_detected
        lookback_laps: Number of laps to average before/after pit (default: 3)
        
    Returns:
        DataFrame with added 'post_pit_gain' column (negative values = improvement)
        
    Example:
        >>> df = compute_post_pit_gain(lap_df)
        >>> beneficial_pits = df[df['post_pit_gain'] < 0]
        >>> print(f"{len(beneficial_pits)} beneficial pit stops")
    """
    logger.info("Computing post-pit performance gains...")
    
    if 'pit_detected' not in lap_df.columns:
        raise ValueError(
            "DataFrame must have 'pit_detected' column. "
            "Run detect_pit_stops() first."
        )
    
    df = lap_df.copy()
    df = df.sort_values(['car_number', 'lap_number'])
    
    # Initialize post_pit_gain column
    df['post_pit_gain'] = np.nan
    
    # For each car, compute gains for pit stops
    for car_number in df['car_number'].unique():
        car_mask = df['car_number'] == car_number
        car_data = df[car_mask].copy()
        
        # Find pit stop laps
        pit_laps = car_data[car_data['pit_detected']].index
        
        for pit_idx in pit_laps:
            # Get position in car's lap sequence
            pit_position = car_data.index.get_loc(pit_idx)
            
            # Calculate average lap time before pit (excluding pit lap)
            pre_pit_start = max(0, pit_position - lookback_laps)
            pre_pit_laps = car_data.iloc[pre_pit_start:pit_position]
            
            if len(pre_pit_laps) > 0:
                avg_pre_pit = pre_pit_laps['lap_seconds'].mean()
            else:
                continue
            
            # Calculate average lap time after pit
            post_pit_end = min(len(car_data), pit_position + lookback_laps + 1)
            post_pit_laps = car_data.iloc[pit_position + 1:post_pit_end]
            
            if len(post_pit_laps) > 0:
                avg_post_pit = post_pit_laps['lap_seconds'].mean()
            else:
                continue
            
            # Compute gain (negative = faster after pit = beneficial)
            gain = avg_post_pit - avg_pre_pit
            df.loc[pit_idx, 'post_pit_gain'] = gain
    
    # Log statistics
    valid_gains = df['post_pit_gain'].dropna()
    if len(valid_gains) > 0:
        beneficial = (valid_gains < 0).sum()
        detrimental = (valid_gains > 0).sum()
        
        logger.info(
            f"Computed {len(valid_gains)} post-pit gains: "
            f"{beneficial} beneficial, {detrimental} detrimental"
        )
        logger.info(
            f"Mean gain: {valid_gains.mean():.3f}s, "
            f"median: {valid_gains.median():.3f}s"
        )
    
    return df


def engineer_features(lap_df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering functions to lap data.
    
    This is a convenience function that applies all feature engineering
    steps in the correct order:
    1. Compute lap deltas
    2. Detect pit stops
    3. Compute tire age
    4. Compute post-pit gains
    
    Args:
        lap_df: DataFrame with columns: car_number, lap_number, lap_seconds
        
    Returns:
        DataFrame with all engineered features added
        
    Example:
        >>> enriched_df = engineer_features(lap_df)
        >>> print(enriched_df.columns)
    """
    logger.info("Starting feature engineering pipeline...")
    
    # Validate input
    required_columns = ['car_number', 'lap_number', 'lap_seconds']
    missing = set(required_columns) - set(lap_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    df = lap_df.copy()
    
    # Apply feature engineering steps
    df = compute_lap_delta(df)
    df = detect_pit_stops(df)
    df = compute_tire_age(df)
    df = compute_post_pit_gain(df)
    
    logger.info("Feature engineering completed successfully")
    
    # Log summary statistics
    logger.info(f"Final dataset: {len(df)} laps, {df['car_number'].nunique()} cars")
    logger.info(f"Features: {list(df.columns)}")
    
    return df


def compute_rolling_statistics(
    lap_df: pd.DataFrame,
    window: int = 3,
    columns: Optional[list] = None
) -> pd.DataFrame:
    """Compute rolling statistics for lap data.
    
    Calculates rolling mean and standard deviation for specified columns.
    Useful for identifying trends and consistency.
    
    Args:
        lap_df: DataFrame with lap data
        window: Rolling window size in laps (default: 3)
        columns: List of columns to compute statistics for (default: ['lap_seconds'])
        
    Returns:
        DataFrame with added rolling statistics columns
    """
    if columns is None:
        columns = ['lap_seconds']
    
    logger.info(f"Computing rolling statistics (window={window})...")
    
    df = lap_df.copy()
    df = df.sort_values(['car_number', 'lap_number'])
    
    for col in columns:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found, skipping")
            continue
        
        # Rolling mean
        df[f'{col}_ma{window}'] = df.groupby('car_number')[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        
        # Rolling standard deviation
        df[f'{col}_std{window}'] = df.groupby('car_number')[col].transform(
            lambda x: x.rolling(window, min_periods=1).std()
        )
    
    logger.info(f"Added rolling statistics for {len(columns)} columns")
    
    return df


def compute_position_changes(lap_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Compute position changes throughout the race.
    
    Estimates race position at each lap based on cumulative lap times.
    
    Args:
        lap_df: DataFrame with lap data
        results_df: DataFrame with final race results
        
    Returns:
        DataFrame with added 'position' column
    """
    logger.info("Computing position changes...")
    
    df = lap_df.copy()
    df = df.sort_values(['car_number', 'lap_number'])
    
    # Compute cumulative time for each car
    df['cumulative_time'] = df.groupby('car_number')['lap_seconds'].cumsum()
    
    # For each lap number, rank cars by cumulative time
    df['position'] = df.groupby('lap_number')['cumulative_time'].rank(method='min')
    
    logger.info("Position changes computed")
    
    return df



def normalize_features(
    lap_df: pd.DataFrame,
    features: Optional[list] = None,
    method: str = "minmax"
) -> Tuple[pd.DataFrame, dict]:
    """Normalize features to [0, 1] range for GraphSAGE training.
    
    Normalizes specified numeric features to a common scale, which is
    required for effective GraphSAGE training. Handles null values with
    mean imputation before normalization.
    
    Args:
        lap_df: DataFrame with lap data
        features: List of feature columns to normalize (default: common numeric features)
        method: Normalization method - "minmax" or "zscore" (default: "minmax")
        
    Returns:
        Tuple of (normalized DataFrame, normalization parameters dict)
        
    Example:
        >>> df, params = normalize_features(lap_df, features=['lap_seconds', 'lap_delta'])
        >>> print(df['lap_seconds_norm'].min(), df['lap_seconds_norm'].max())
        0.0 1.0
    """
    if features is None:
        features = ['lap_seconds', 'lap_delta', 'tire_age', 'track_temp', 'position']
    
    logger.info(f"Normalizing {len(features)} features using {method} method...")
    
    df = lap_df.copy()
    normalization_params = {}
    
    for feature in features:
        if feature not in df.columns:
            logger.warning(f"Feature '{feature}' not found in DataFrame, skipping")
            continue
        
        # Handle null values with mean imputation
        null_count = df[feature].isna().sum()
        if null_count > 0:
            mean_value = df[feature].mean()
            df[feature] = df[feature].fillna(mean_value)
            logger.info(f"Imputed {null_count} null values in '{feature}' with mean={mean_value:.3f}")
        
        # Normalize based on method
        if method == "minmax":
            # Min-max normalization to [0, 1]
            min_val = df[feature].min()
            max_val = df[feature].max()
            
            if max_val - min_val > 0:
                df[f'{feature}_norm'] = (df[feature] - min_val) / (max_val - min_val)
            else:
                # All values are the same
                df[f'{feature}_norm'] = 0.5
                logger.warning(f"Feature '{feature}' has constant value, setting normalized to 0.5")
            
            normalization_params[feature] = {
                'method': 'minmax',
                'min': float(min_val),
                'max': float(max_val)
            }
            
            logger.info(
                f"Normalized '{feature}': min={min_val:.3f}, max={max_val:.3f} -> [0, 1]"
            )
            
        elif method == "zscore":
            # Z-score normalization (mean=0, std=1)
            mean_val = df[feature].mean()
            std_val = df[feature].std()
            
            if std_val > 0:
                df[f'{feature}_norm'] = (df[feature] - mean_val) / std_val
            else:
                # All values are the same
                df[f'{feature}_norm'] = 0.0
                logger.warning(f"Feature '{feature}' has zero std, setting normalized to 0.0")
            
            normalization_params[feature] = {
                'method': 'zscore',
                'mean': float(mean_val),
                'std': float(std_val)
            }
            
            logger.info(
                f"Normalized '{feature}': mean={mean_val:.3f}, std={std_val:.3f} -> z-score"
            )
        
        else:
            raise ValueError(f"Unknown normalization method: {method}. Use 'minmax' or 'zscore'")
    
    logger.info(f"Normalization complete for {len(normalization_params)} features")
    
    return df, normalization_params


def denormalize_features(
    lap_df: pd.DataFrame,
    normalization_params: dict
) -> pd.DataFrame:
    """Denormalize features back to original scale.
    
    Reverses the normalization applied by normalize_features() using
    the stored normalization parameters.
    
    Args:
        lap_df: DataFrame with normalized features
        normalization_params: Dictionary of normalization parameters from normalize_features()
        
    Returns:
        DataFrame with denormalized features
        
    Example:
        >>> df, params = normalize_features(lap_df)
        >>> df_original = denormalize_features(df, params)
    """
    logger.info("Denormalizing features...")
    
    df = lap_df.copy()
    
    for feature, params in normalization_params.items():
        norm_col = f'{feature}_norm'
        
        if norm_col not in df.columns:
            logger.warning(f"Normalized column '{norm_col}' not found, skipping")
            continue
        
        method = params['method']
        
        if method == 'minmax':
            # Reverse min-max normalization
            min_val = params['min']
            max_val = params['max']
            df[f'{feature}_denorm'] = df[norm_col] * (max_val - min_val) + min_val
            
        elif method == 'zscore':
            # Reverse z-score normalization
            mean_val = params['mean']
            std_val = params['std']
            df[f'{feature}_denorm'] = df[norm_col] * std_val + mean_val
        
        logger.debug(f"Denormalized '{feature}'")
    
    logger.info(f"Denormalization complete for {len(normalization_params)} features")
    
    return df


def prepare_graphsage_features(
    lap_df: pd.DataFrame,
    feature_columns: Optional[list] = None,
    normalize: bool = True
) -> Tuple[pd.DataFrame, dict]:
    """Prepare features specifically for GraphSAGE training.
    
    This function prepares lap data for GraphSAGE by:
    1. Selecting relevant numeric features
    2. Handling null values with mean imputation
    3. Normalizing features to [0, 1] range
    4. Validating feature quality
    
    Args:
        lap_df: DataFrame with lap data
        feature_columns: List of features to prepare (default: common numeric features)
        normalize: Whether to normalize features (default: True)
        
    Returns:
        Tuple of (prepared DataFrame, metadata dict)
        
    Example:
        >>> df, metadata = prepare_graphsage_features(lap_df)
        >>> print(metadata['features'])
        ['lap_seconds_norm', 'lap_delta_norm', 'tire_age_norm']
    """
    if feature_columns is None:
        feature_columns = ['lap_seconds', 'lap_delta', 'tire_age', 'track_temp', 'position']
    
    logger.info("=" * 60)
    logger.info("Preparing features for GraphSAGE training")
    logger.info("=" * 60)
    logger.info(f"Input features: {feature_columns}")
    
    df = lap_df.copy()
    metadata = {
        'original_features': feature_columns,
        'prepared_features': [],
        'normalization_params': {},
        'null_imputation': {},
        'feature_stats': {}
    }
    
    # Validate features exist
    available_features = []
    for feature in feature_columns:
        if feature in df.columns:
            available_features.append(feature)
        else:
            logger.warning(f"Feature '{feature}' not found in DataFrame")
    
    if not available_features:
        raise ValueError("No valid features found in DataFrame")
    
    logger.info(f"Available features: {available_features}")
    
    # Handle null values and collect statistics
    for feature in available_features:
        null_count = df[feature].isna().sum()
        null_pct = (null_count / len(df)) * 100
        
        if null_count > 0:
            mean_value = df[feature].mean()
            df[feature] = df[feature].fillna(mean_value)
            metadata['null_imputation'][feature] = {
                'null_count': int(null_count),
                'null_percentage': float(null_pct),
                'imputed_value': float(mean_value)
            }
            logger.info(f"  {feature}: imputed {null_count} nulls ({null_pct:.1f}%) with mean={mean_value:.3f}")
        
        # Collect feature statistics
        metadata['feature_stats'][feature] = {
            'min': float(df[feature].min()),
            'max': float(df[feature].max()),
            'mean': float(df[feature].mean()),
            'std': float(df[feature].std()),
            'count': int(df[feature].count())
        }
    
    # Normalize features if requested
    if normalize:
        df, norm_params = normalize_features(df, available_features, method="minmax")
        metadata['normalization_params'] = norm_params
        metadata['prepared_features'] = [f'{f}_norm' for f in available_features]
    else:
        metadata['prepared_features'] = available_features
    
    # Validate prepared features
    logger.info("\nValidating prepared features:")
    for feature in metadata['prepared_features']:
        if feature in df.columns:
            min_val = df[feature].min()
            max_val = df[feature].max()
            null_count = df[feature].isna().sum()
            
            logger.info(f"  {feature}: min={min_val:.3f}, max={max_val:.3f}, nulls={null_count}")
            
            if null_count > 0:
                logger.warning(f"  WARNING: {feature} still has {null_count} null values!")
    
    logger.info("=" * 60)
    logger.info("✓ Feature preparation complete")
    logger.info(f"  Prepared {len(metadata['prepared_features'])} features")
    logger.info("=" * 60)
    
    return df, metadata
