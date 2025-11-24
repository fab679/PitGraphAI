"""Feature extraction module for machine learning.

This module provides functions to extract features from Neo4j for model training,
including graph embeddings, engineered features, and label generation.
"""

import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from graphdatascience import GraphDataScience

logger = logging.getLogger(__name__)


class FeatureExtractionError(Exception):
    """Exception raised for feature extraction errors."""
    pass


def extract_lap_features(
    gds: GraphDataScience,
    car_number: Optional[int] = None,
    lap_number: Optional[int] = None
) -> pd.DataFrame:
    """Extract features for specific lap or all laps from Neo4j.
    
    Queries Neo4j for lap features including graph embeddings (fastRP_emb),
    engineered features (lap_delta, tire_age), and GDS algorithm results
    (community, centrality).
    
    Args:
        gds: GraphDataScience client instance
        car_number: Optional car number to filter (None for all cars)
        lap_number: Optional lap number to filter (None for all laps)
        
    Returns:
        DataFrame with columns:
            - car_number: Car identifier
            - lap_number: Lap sequence number
            - lap_seconds: Lap time in seconds
            - lap_delta: Time difference from previous lap
            - tire_age: Laps since last pit stop
            - position: Race position (if available)
            - fastRP_emb: FastRP embedding vector (64-dim list)
            - community: Louvain community ID
            - centrality: Betweenness centrality score
            - post_pit_gain: Performance gain after pit (for labeled data)
            
    Raises:
        FeatureExtractionError: If query fails or required properties are missing
        
    Example:
        >>> with get_gds_client() as gds:
        ...     features = extract_lap_features(gds, car_number=72)
        ...     print(f"Extracted {len(features)} lap features")
    """
    logger.info("Extracting lap features from Neo4j...")
    
    try:
        # Build Cypher query with optional filters
        query = """
        MATCH (c:Car)-[:DROVE]->(l:Lap)
        WHERE 1=1
        """
        
        params = {}
        
        if car_number is not None:
            query += " AND c.number = $car_number"
            params["car_number"] = car_number
            
        if lap_number is not None:
            query += " AND l.lap_number = $lap_number"
            params["lap_number"] = lap_number
        
        query += """
        RETURN 
            c.number AS car_number,
            l.lap_number AS lap_number,
            l.lap_seconds AS lap_seconds,
            l.lap_delta AS lap_delta,
            l.tire_age AS tire_age,
            l.position AS position,
            l.fastRP_emb AS fastRP_emb,
            l.sage_emb AS sage_emb,
            l.community AS community,
            l.centrality AS centrality,
            l.post_pit_gain AS post_pit_gain
        ORDER BY c.number, l.lap_number
        """
        
        logger.debug(f"Executing query with params: {params}")
        result = gds.run_cypher(query, params)
        
        if result.empty:
            logger.warning("No lap features found matching criteria")
            return pd.DataFrame()
        
        logger.info(
            f"Extracted {len(result)} lap features "
            f"({result['car_number'].nunique()} cars)"
        )
        
        # Log feature availability
        feature_counts = {
            "fastRP_emb": result["fastRP_emb"].notna().sum(),
            "community": result["community"].notna().sum(),
            "centrality": result["centrality"].notna().sum(),
            "post_pit_gain": result["post_pit_gain"].notna().sum()
        }
        logger.debug(f"Feature availability: {feature_counts}")
        
        return result
        
    except Exception as e:
        logger.error(f"Failed to extract lap features: {e}", exc_info=True)
        raise FeatureExtractionError(f"Failed to extract lap features: {e}") from e


def combine_features(
    embeddings: np.ndarray,
    engineered_features: pd.DataFrame
) -> np.ndarray:
    """Combine graph embeddings with engineered features into feature matrix.
    
    Creates a unified feature matrix by concatenating FastRP embeddings
    with engineered features (lap_delta, tire_age, etc.). Handles missing
    values and normalizes numerical features.
    
    Args:
        embeddings: Array of shape (n_samples, embedding_dim) with FastRP embeddings
        engineered_features: DataFrame with engineered features
        
    Returns:
        Feature matrix of shape (n_samples, total_features) where
        total_features = embedding_dim + n_engineered_features
        
    Raises:
        FeatureExtractionError: If shapes don't match or required columns are missing
        
    Example:
        >>> emb = np.array([[0.1, 0.2], [0.3, 0.4]])  # 2 samples, 2-dim embeddings
        >>> features = pd.DataFrame({"lap_delta": [1.0, 2.0], "tire_age": [5, 6]})
        >>> combined = combine_features(emb, features)
        >>> print(combined.shape)  # (2, 4)
    """
    logger.info("Combining graph embeddings with engineered features...")
    
    # Validate inputs
    if len(embeddings) != len(engineered_features):
        raise FeatureExtractionError(
            f"Shape mismatch: embeddings={len(embeddings)}, "
            f"features={len(engineered_features)}"
        )
    
    # Define engineered feature columns to use
    feature_columns = [
        "lap_delta", "tire_age", "position", "lap_seconds", 
        "centrality", "community"
    ]
    
    # Extract available features
    available_features = [col for col in feature_columns if col in engineered_features.columns]
    
    if not available_features:
        logger.warning("No engineered features available, using embeddings only")
        return embeddings
    
    logger.debug(f"Using engineered features: {available_features}")
    
    # Extract feature values
    feature_values = engineered_features[available_features].values
    
    # Handle missing values (forward fill, then fill with 0)
    feature_df = pd.DataFrame(feature_values, columns=available_features, dtype=float)
    # Use forward fill for missing values
    for col in feature_df.columns:
        feature_df[col] = feature_df[col].ffill().fillna(0.0)
    feature_values = feature_df.values
    
    # Normalize numerical features (z-score normalization)
    feature_values = normalize_features(feature_values)
    
    # Concatenate embeddings and features
    combined = np.concatenate([embeddings, feature_values], axis=1)
    
    logger.info(
        f"Combined features: {combined.shape[1]} total "
        f"({embeddings.shape[1]} embedding + {feature_values.shape[1]} engineered)"
    )
    
    return combined


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize features using z-score normalization.
    
    Applies z-score normalization (mean=0, std=1) to each feature column.
    Handles constant features (std=0) by leaving them unchanged.
    
    Args:
        features: Feature matrix of shape (n_samples, n_features)
        
    Returns:
        Normalized feature matrix with same shape
        
    Example:
        >>> features = np.array([[1, 10], [2, 20], [3, 30]])
        >>> normalized = normalize_features(features)
        >>> print(normalized.mean(axis=0))  # Should be close to [0, 0]
    """
    logger.debug("Normalizing features (z-score)...")
    
    # Compute mean and std for each feature
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    
    # Avoid division by zero for constant features
    std[std == 0] = 1.0
    
    # Apply z-score normalization
    normalized = (features - mean) / std
    
    logger.debug(
        f"Normalized {features.shape[1]} features: "
        f"mean={normalized.mean():.4f}, std={normalized.std():.4f}"
    )
    
    return normalized


def create_labels(lap_df: pd.DataFrame, threshold: float = 0.0) -> np.ndarray:
    """Generate binary labels for pit stop benefit prediction.
    
    Creates binary labels where 1 indicates a beneficial pit stop
    (post_pit_gain < threshold) and 0 indicates not beneficial or no pit.
    
    Args:
        lap_df: DataFrame with 'post_pit_gain' column
        threshold: Threshold for beneficial pit (default: 0.0)
                   Negative gain = faster after pit = beneficial
        
    Returns:
        Binary label array of shape (n_samples,) with values 0 or 1
        
    Raises:
        FeatureExtractionError: If 'post_pit_gain' column is missing
        
    Example:
        >>> df = pd.DataFrame({"post_pit_gain": [-1.5, 0.5, -0.3, np.nan]})
        >>> labels = create_labels(df)
        >>> print(labels)  # [1, 0, 1, 0]
    """
    logger.info("Creating binary labels for pit stop benefit...")
    
    if "post_pit_gain" not in lap_df.columns:
        raise FeatureExtractionError(
            "DataFrame must have 'post_pit_gain' column. "
            "Ensure feature engineering has been run."
        )
    
    # Create binary labels: 1 if beneficial (gain < threshold), 0 otherwise
    # Note: negative gain means faster after pit = beneficial
    labels = (lap_df["post_pit_gain"] < threshold).astype(int)
    
    # Treat NaN as not beneficial (0)
    labels = labels.fillna(0).values
    
    # Log label distribution
    positive_count = labels.sum()
    negative_count = len(labels) - positive_count
    positive_pct = 100 * positive_count / len(labels) if len(labels) > 0 else 0
    
    logger.info(
        f"Created {len(labels)} labels: "
        f"{positive_count} beneficial ({positive_pct:.1f}%), "
        f"{negative_count} not beneficial ({100-positive_pct:.1f}%)"
    )
    
    return labels


def extract_embeddings_from_list(lap_df: pd.DataFrame, embedding_col: str = "fastRP_emb") -> np.ndarray:
    """Extract embeddings from list format to numpy array.
    
    Converts the embedding column (which contains lists) into a
    2D numpy array suitable for machine learning.
    
    Args:
        lap_df: DataFrame with embedding column containing embedding lists
        embedding_col: Name of the embedding column (default: "fastRP_emb")
        
    Returns:
        Embedding matrix of shape (n_samples, embedding_dim)
        
    Raises:
        FeatureExtractionError: If embeddings are missing or malformed
        
    Example:
        >>> df = pd.DataFrame({"fastRP_emb": [[0.1, 0.2], [0.3, 0.4]]})
        >>> embeddings = extract_embeddings_from_list(df)
        >>> print(embeddings.shape)  # (2, 2)
        
        >>> df = pd.DataFrame({"sage_emb": [[0.1, 0.2], [0.3, 0.4]]})
        >>> embeddings = extract_embeddings_from_list(df, embedding_col="sage_emb")
        >>> print(embeddings.shape)  # (2, 2)
    """
    logger.debug(f"Extracting embeddings from {embedding_col} column...")
    
    if embedding_col not in lap_df.columns:
        raise FeatureExtractionError(
            f"DataFrame must have '{embedding_col}' column. "
            f"Ensure the appropriate GDS algorithm has been run."
        )
    
    # Filter out rows with missing embeddings
    valid_mask = lap_df[embedding_col].notna()
    valid_embeddings = lap_df.loc[valid_mask, embedding_col]
    
    if len(valid_embeddings) == 0:
        raise FeatureExtractionError(
            f"No valid embeddings found in '{embedding_col}' column. "
            f"Ensure the appropriate GDS algorithm has been run and written to nodes."
        )
    
    # Convert list of lists to numpy array
    try:
        embeddings = np.array(valid_embeddings.tolist())
    except (ValueError, TypeError) as e:
        raise FeatureExtractionError(
            f"Failed to convert embeddings to array: {e}"
        ) from e
    
    logger.debug(f"Extracted embeddings: shape={embeddings.shape}")
    
    return embeddings


def prepare_training_data(
    gds: GraphDataScience,
    car_number: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Prepare complete training data from Neo4j.
    
    Convenience function that extracts features, combines them, and creates
    labels in a single call. Returns data ready for model training.
    
    Args:
        gds: GraphDataScience client instance
        car_number: Optional car number to filter (None for all cars)
        
    Returns:
        Tuple of (X, y, metadata) where:
            - X: Feature matrix of shape (n_samples, n_features)
            - y: Label array of shape (n_samples,)
            - metadata: DataFrame with car_number, lap_number for reference
            
    Raises:
        FeatureExtractionError: If data extraction or preparation fails
        
    Example:
        >>> with get_gds_client() as gds:
        ...     X, y, metadata = prepare_training_data(gds)
        ...     print(f"Training data: {X.shape}, labels: {y.shape}")
    """
    logger.info("Preparing training data from Neo4j...")
    
    # Extract lap features
    lap_df = extract_lap_features(gds, car_number=car_number)
    
    if lap_df.empty:
        raise FeatureExtractionError("No lap data found")
    
    # Filter to only laps with embeddings and post_pit_gain (labeled data)
    valid_mask = (
        lap_df["fastRP_emb"].notna() & 
        lap_df["post_pit_gain"].notna()
    )
    
    labeled_df = lap_df[valid_mask].copy()
    
    if labeled_df.empty:
        raise FeatureExtractionError(
            "No labeled data found. Ensure GDS algorithms have been run "
            "and post_pit_gain has been computed."
        )
    
    logger.info(
        f"Found {len(labeled_df)} labeled samples "
        f"({100*len(labeled_df)/len(lap_df):.1f}% of total laps)"
    )
    
    # Extract embeddings
    embeddings = extract_embeddings_from_list(labeled_df)
    
    # Combine with engineered features
    X = combine_features(embeddings, labeled_df)
    
    # Create labels
    y = create_labels(labeled_df)
    
    # Create metadata for reference
    metadata = labeled_df[["car_number", "lap_number"]].copy()
    
    logger.info(
        f"Prepared training data: X={X.shape}, y={y.shape}, "
        f"positive_rate={100*y.mean():.1f}%"
    )
    
    return X, y, metadata


def get_feature_names(embedding_dim: int = 64) -> List[str]:
    """Get feature names for the combined feature matrix.
    
    Returns a list of feature names corresponding to the columns
    in the feature matrix created by combine_features().
    
    Args:
        embedding_dim: Dimension of FastRP embeddings (default: 64)
        
    Returns:
        List of feature names
        
    Example:
        >>> names = get_feature_names(embedding_dim=64)
        >>> print(len(names))  # 70 (64 embedding + 6 engineered)
    """
    # Embedding feature names
    embedding_names = [f"emb_{i}" for i in range(embedding_dim)]
    
    # Engineered feature names
    engineered_names = [
        "lap_delta", "tire_age", "position", "lap_seconds",
        "centrality", "community"
    ]
    
    return embedding_names + engineered_names
