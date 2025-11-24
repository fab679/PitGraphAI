#!/usr/bin/env python3
"""Baseline model training script for PitGraph AI.

This script trains a Logistic Regression classifier to predict beneficial
pit stop opportunities using graph embeddings and engineered features.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Tuple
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
from etl.features import prepare_training_data, get_feature_names
from exceptions import ModelError

logger = logging.getLogger(__name__)

# Alias for backward compatibility
ModelTrainingError = ModelError


def load_training_data(
    car_number: int = None
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load features and labels from Neo4j using GDS client.
    
    Args:
        car_number: Optional car number to filter training data
        
    Returns:
        Tuple of (X, y, metadata) where:
            - X: Feature matrix
            - y: Label array
            - metadata: DataFrame with car_number, lap_number
            
    Raises:
        ModelTrainingError: If data loading fails
    """
    logger.info("Loading training data from Neo4j...")
    
    try:
        with get_gds_client() as gds:
            X, y, metadata = prepare_training_data(gds, car_number=car_number)
            
        logger.info(
            f"Loaded training data: {X.shape[0]} samples, "
            f"{X.shape[1]} features"
        )
        
        return X, y, metadata
        
    except Exception as e:
        logger.error(f"Failed to load training data: {e}", exc_info=True)
        raise ModelTrainingError(f"Failed to load training data: {e}") from e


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
        
    Raises:
        ModelTrainingError: If training fails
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
        
        # Log coefficient statistics
        coef_mean = np.abs(model.coef_).mean()
        coef_max = np.abs(model.coef_).max()
        logger.debug(f"Coefficient stats: mean={coef_mean:.4f}, max={coef_max:.4f}")
        
        return model
        
    except Exception as e:
        logger.error(f"Model training failed: {e}", exc_info=True)
        raise ModelTrainingError(f"Model training failed: {e}") from e


def evaluate_model(
    model: LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """Evaluate model on test set and return metrics.
    
    Computes AUC, precision, recall, and F1-score on the test set.
    
    Args:
        model: Trained model
        X_test: Test feature matrix
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics:
            - auc: Area under ROC curve
            - precision: Precision score
            - recall: Recall score
            - f1: F1-score
            - accuracy: Accuracy score
            
    Raises:
        ModelTrainingError: If evaluation fails
    """
    logger.info("Evaluating model on test set...")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        metrics = {
            "auc": roc_auc_score(y_test, y_pred_proba),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "accuracy": (y_pred == y_test).mean()
        }
        
        # Log metrics
        logger.info("=" * 60)
        logger.info("Model Evaluation Results")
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
        
        # Warning if AUC is low
        if metrics["auc"] < 0.6:
            logger.warning(
                f"⚠ Low model performance: AUC={metrics['auc']:.4f} < 0.6. "
                "Consider feature engineering or more training data."
            )
        
        return metrics
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}", exc_info=True)
        raise ModelTrainingError(f"Model evaluation failed: {e}") from e


def log_feature_importance(
    model: LogisticRegression,
    feature_names: list,
    top_n: int = 10
) -> None:
    """Log feature importance based on model coefficients.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        top_n: Number of top features to display (default: 10)
    """
    logger.info(f"\nTop {top_n} Most Important Features:")
    logger.info("=" * 60)
    
    # Get absolute coefficients
    coef = model.coef_[0]
    abs_coef = np.abs(coef)
    
    # Get top features
    top_indices = np.argsort(abs_coef)[-top_n:][::-1]
    
    for i, idx in enumerate(top_indices, 1):
        feature_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        logger.info(
            f"{i:2d}. {feature_name:20s} "
            f"coef={coef[idx]:+.4f} (|coef|={abs_coef[idx]:.4f})"
        )
    
    logger.info("=" * 60)


def save_model(
    model: LogisticRegression,
    metrics: Dict[str, float],
    feature_names: list,
    output_path: str
) -> None:
    """Save trained model to disk with metadata.
    
    Args:
        model: Trained model
        metrics: Evaluation metrics
        feature_names: List of feature names
        output_path: Path to save model file
        
    Raises:
        ModelTrainingError: If saving fails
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
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "model_type": "LogisticRegression",
            "training_date": pd.Timestamp.now().isoformat()
        }
        
        # Save using joblib
        joblib.dump(model_package, output_path)
        
        logger.info(f"✓ Model saved successfully to {output_path}")
        logger.info(f"Model size: {Path(output_path).stat().st_size / 1024:.1f} KB")
        
    except Exception as e:
        logger.error(f"Failed to save model: {e}", exc_info=True)
        raise ModelTrainingError(f"Failed to save model: {e}") from e


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train baseline pit stop prediction model"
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
        default=None,
        help=f"Output path for model (default: {settings.trained_model_path})"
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
    logger.info("PitGraph AI - Baseline Model Training")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Car filter: {args.car or 'all cars'}")
    logger.info(f"  Test size: {args.test_size}")
    logger.info(f"  Random state: {args.random_state}")
    logger.info(f"  Output: {args.output or settings.trained_model_path}")
    logger.info("=" * 60)
    
    try:
        # Step 1: Load training data
        logger.info("\n[1/5] Loading training data...")
        X, y, metadata = load_training_data(car_number=args.car)
        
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
        
        # Log feature importance
        feature_names = get_feature_names(embedding_dim=settings.embedding_dimension)
        log_feature_importance(model, feature_names, top_n=10)
        
        # Step 5: Save model
        logger.info("\n[5/5] Saving model...")
        output_path = args.output or settings.trained_model_path
        save_model(model, metrics, feature_names, output_path)
        
        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("Training Complete!")
        logger.info("=" * 60)
        logger.info(f"Model saved to: {output_path}")
        logger.info(f"AUC: {metrics['auc']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1-Score: {metrics['f1']:.4f}")
        logger.info("=" * 60)
        
        # Exit with success
        return 0
        
    except ModelTrainingError as e:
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
