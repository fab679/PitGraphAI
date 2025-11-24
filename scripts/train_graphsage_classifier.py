#!/usr/bin/env python3
"""GraphSAGE classifier training script for PitGraph AI.

This script trains a Logistic Regression classifier to predict beneficial
pit stop opportunities using GraphSAGE embeddings and engineered features.

This is separate from the GraphSAGE embedding generation (train_graphsage.py).
This script trains a downstream classifier using the generated embeddings.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from db import get_gds_client
from logging_config import setup_logging
from etl.features import extract_lap_features, extract_embeddings_from_list, combine_features, create_labels
from exceptions import ModelError

logger = logging.getLogger(__name__)


def prepare_graphsage_training_data(
    gds,
    car_number: Optional[int] = None,
    embedding_property: str = "sage_emb"
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Prepare training data using GraphSAGE embeddings.
    
    Args:
        gds: GraphDataScience client instance
        car_number: Optional car number to filter (None for all cars)
        embedding_property: Name of embedding property (default: sage_emb)
        
    Returns:
        Tuple of (X, y, metadata) where:
            - X: Feature matrix with GraphSAGE embeddings
            - y: Label array
            - metadata: DataFrame with car_number, lap_number
            
    Raises:
        ModelError: If data extraction fails
    """
    logger.info(f"Preparing training data with {embedding_property} embeddings...")
    
    try:
        # Extract lap features
        lap_df = extract_lap_features(gds, car_number=car_number)
        
        if lap_df.empty:
            raise ModelError("No lap data found")
        
        # Filter to only laps with GraphSAGE embeddings and labels
        valid_mask = (
            lap_df[embedding_property].notna() & 
            lap_df["post_pit_gain"].notna()
        )
        
        labeled_df = lap_df[valid_mask].copy()
        
        if labeled_df.empty:
            raise ModelError(
                f"No labeled data found with {embedding_property} embeddings. "
                f"Ensure GraphSAGE training has been run: "
                f"python scripts/train_graphsage.py --graph-name race_graph --model-name pit_sage_model"
            )
        
        logger.info(
            f"Found {len(labeled_df)} labeled samples with {embedding_property} "
            f"({100*len(labeled_df)/len(lap_df):.1f}% of total laps)"
        )
        
        # Extract GraphSAGE embeddings
        embeddings = extract_embeddings_from_list(labeled_df, embedding_col=embedding_property)
        
        # Combine with engineered features
        X = combine_features(embeddings, labeled_df)
        
        # Create labels
        y = create_labels(labeled_df)
        
        # Create metadata
        metadata = labeled_df[["car_number", "lap_number"]].copy()
        
        logger.info(
            f"Prepared training data: X={X.shape}, y={y.shape}, "
            f"positive_rate={100*y.mean():.1f}%"
        )
        
        return X, y, metadata
        
    except Exception as e:
        logger.error(f"Failed to prepare training data: {e}", exc_info=True)
        raise ModelError(f"Failed to prepare training data: {e}") from e


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_iter: int = 2000,
    random_state: int = 42
) -> LogisticRegression:
    """Train Logistic Regression classifier with balanced class weights.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        max_iter: Maximum iterations for solver (default: 2000)
        random_state: Random seed for reproducibility (default: 42)
        
    Returns:
        Trained LogisticRegression model
    """
    logger.info("Training Logistic Regression classifier...")
    logger.info(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    
    # Log class distribution
    unique, counts = np.unique(y_train, return_counts=True)
    class_dist = dict(zip(unique, counts))
    logger.info(f"Training class distribution: {class_dist}")
    
    try:
        # Initialize model with balanced class weights
        model = LogisticRegression(
            max_iter=max_iter,
            solver='lbfgs',
            class_weight='balanced',
            random_state=random_state,
            n_jobs=-1  # Use all CPU cores
        )
        
        # Train model
        logger.info("Fitting model...")
        model.fit(X_train, y_train)
        
        logger.info("✓ Model training completed")
        
        return model
        
    except Exception as e:
        logger.error(f"Model training failed: {e}", exc_info=True)
        raise ModelError(f"Model training failed: {e}") from e


def evaluate_model(
    model: LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """Evaluate model on test set and return metrics.
    
    Args:
        model: Trained model
        X_test: Test feature matrix
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Evaluating model on test set...")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        metrics = {
            "auc": float(roc_auc_score(y_test, y_pred_proba)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "accuracy": float((y_pred == y_test).mean())
        }
        
        # Log metrics
        logger.info("=" * 60)
        logger.info("GraphSAGE Model Evaluation Results")
        logger.info("=" * 60)
        logger.info(f"AUC-ROC:   {metrics['auc']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall:    {metrics['recall']:.4f}")
        logger.info(f"F1-Score:  {metrics['f1']:.4f}")
        logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
        logger.info("=" * 60)
        
        # Log classification report
        logger.info("\nClassification Report:")
        report = classification_report(y_test, y_pred, zero_division=0)
        logger.info(f"\n{report}")
        
        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info("\nConfusion Matrix:")
        logger.info(f"TN={cm[0,0]}, FP={cm[0,1]}")
        logger.info(f"FN={cm[1,0]}, TP={cm[1,1]}")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}", exc_info=True)
        raise ModelError(f"Model evaluation failed: {e}") from e


def save_model(
    model: LogisticRegression,
    metrics: Dict[str, float],
    output_path: str
) -> None:
    """Save trained model to disk with metadata.
    
    Args:
        model: Trained model
        metrics: Evaluation metrics
        output_path: Path to save model file
    """
    logger.info(f"Saving model to {output_path}...")
    
    try:
        # Create output directory if needed
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create model package with metadata
        model_package = {
            "model": model,
            "metrics": metrics,
            "n_features": model.n_features_in_,
            "model_type": "LogisticRegression",
            "embedding_type": "GraphSAGE",
            "training_date": pd.Timestamp.now().isoformat()
        }
        
        # Save using joblib
        joblib.dump(model_package, output_path)
        
        logger.info(f"✓ Model saved successfully to {output_path}")
        logger.info(f"Model size: {Path(output_path).stat().st_size / 1024:.1f} KB")
        
    except Exception as e:
        logger.error(f"Failed to save model: {e}", exc_info=True)
        raise ModelError(f"Failed to save model: {e}") from e


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train GraphSAGE classifier for pit stop prediction"
    )
    parser.add_argument(
        "--car",
        type=int,
        default=None,
        help="Train on specific car only (default: all cars)"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size as fraction (default: 0.2)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/graphsage_model.pkl",
        help="Output path for model (default: models/graphsage_model.pkl)"
    )
    parser.add_argument(
        "--embedding-property",
        type=str,
        default="sage_emb",
        help="Name of GraphSAGE embedding property (default: sage_emb)"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level=args.log_level, force=True)
    
    logger.info("=" * 60)
    logger.info("PitGraph AI - GraphSAGE Classifier Training")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Car filter: {args.car or 'all cars'}")
    logger.info(f"  Test size: {args.test_size}")
    logger.info(f"  Embedding property: {args.embedding_property}")
    logger.info(f"  Random state: {args.random_state}")
    logger.info(f"  Output: {args.output}")
    logger.info("=" * 60)
    
    try:
        # Step 1: Load training data with GraphSAGE embeddings
        logger.info("\n[1/5] Loading training data with GraphSAGE embeddings...")
        with get_gds_client() as gds:
            X, y, metadata = prepare_graphsage_training_data(
                gds,
                car_number=args.car,
                embedding_property=args.embedding_property
            )
        
        # Step 2: Split data
        logger.info(f"\n[2/5] Splitting data (test_size={args.test_size})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=y
        )
        logger.info(f"Train set: {len(X_train)} samples")
        logger.info(f"Test set:  {len(X_test)} samples")
        
        # Step 3: Train model
        logger.info("\n[3/5] Training model...")
        model = train_model(X_train, y_train, random_state=args.random_state)
        
        # Step 4: Evaluate model
        logger.info("\n[4/5] Evaluating model...")
        metrics = evaluate_model(model, X_test, y_test)
        
        # Step 5: Save model
        logger.info("\n[5/5] Saving model...")
        save_model(model, metrics, args.output)
        
        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("Training Complete!")
        logger.info("=" * 60)
        logger.info(f"Model saved to: {args.output}")
        logger.info(f"AUC: {metrics['auc']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1-Score: {metrics['f1']:.4f}")
        logger.info("=" * 60)
        
        # Exit with success
        return 0
        
    except ModelError as e:
        logger.error(f"Training failed: {e}")
        return 1
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return 130
        
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
