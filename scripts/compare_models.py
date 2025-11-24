#!/usr/bin/env python3
"""Model comparison script for PitGraph AI.

This script compares the performance of baseline (FastRP) and GraphSAGE models
on the same test set and generates a comparison report.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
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


def load_models(
    baseline_path: str = "models/baseline_model.pkl",
    graphsage_path: str = "models/graphsage_model.pkl"
) -> Tuple[Any, Any]:
    """Load both trained models.
    
    Args:
        baseline_path: Path to baseline model file
        graphsage_path: Path to GraphSAGE model file
        
    Returns:
        Tuple of (baseline_model, graphsage_model)
        
    Raises:
        ModelError: If models cannot be loaded
    """
    logger.info("Loading trained models...")
    
    try:
        # Load baseline model
        if not Path(baseline_path).exists():
            raise ModelError(f"Baseline model not found at {baseline_path}")
        
        baseline_package = joblib.load(baseline_path)
        baseline_model = baseline_package["model"]
        logger.info(f"✓ Loaded baseline model from {baseline_path}")
        logger.info(f"  Training date: {baseline_package.get('training_date', 'unknown')}")
        logger.info(f"  Features: {baseline_package.get('n_features', 'unknown')}")
        
        # Load GraphSAGE model
        if not Path(graphsage_path).exists():
            raise ModelError(f"GraphSAGE model not found at {graphsage_path}")
        
        graphsage_package = joblib.load(graphsage_path)
        graphsage_model = graphsage_package["model"]
        logger.info(f"✓ Loaded GraphSAGE model from {graphsage_path}")
        logger.info(f"  Training date: {graphsage_package.get('training_date', 'unknown')}")
        logger.info(f"  Features: {graphsage_package.get('n_features', 'unknown')}")
        
        return baseline_model, graphsage_model
        
    except Exception as e:
        logger.error(f"Failed to load models: {e}", exc_info=True)
        raise ModelError(f"Failed to load models: {e}") from e


def prepare_comparison_data(
    gds,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare data for model comparison.
    
    Extracts features with both FastRP and GraphSAGE embeddings for fair comparison.
    
    Args:
        gds: GraphDataScience client instance
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_baseline_test, X_graphsage_test, y_test, y_train, metadata)
    """
    logger.info("Preparing comparison data...")
    
    try:
        # Extract lap features
        lap_df = extract_lap_features(gds)
        
        if lap_df.empty:
            raise ModelError("No lap data found")
        
        # Filter to laps with both embeddings and labels
        valid_mask = (
            lap_df["fastRP_emb"].notna() & 
            lap_df["sage_emb"].notna() &
            lap_df["post_pit_gain"].notna()
        )
        
        labeled_df = lap_df[valid_mask].copy()
        
        if labeled_df.empty:
            raise ModelError(
                "No data found with both FastRP and GraphSAGE embeddings. "
                "Ensure both GDS pipeline and GraphSAGE training have been run."
            )
        
        logger.info(f"Found {len(labeled_df)} samples with both embeddings")
        
        # Extract both types of embeddings
        fastRP_embeddings = extract_embeddings_from_list(labeled_df, embedding_col="fastRP_emb")
        sage_embeddings = extract_embeddings_from_list(labeled_df, embedding_col="sage_emb")
        
        # Combine with engineered features
        X_baseline = combine_features(fastRP_embeddings, labeled_df)
        X_graphsage = combine_features(sage_embeddings, labeled_df)
        
        # Create labels
        y = create_labels(labeled_df)
        
        # Split data (same split for both models)
        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        X_baseline_test = X_baseline[test_idx]
        X_graphsage_test = X_graphsage[test_idx]
        y_test = y[test_idx]
        y_train = y[train_idx]
        
        logger.info(f"Test set: {len(y_test)} samples")
        logger.info(f"Positive rate: {100*y_test.mean():.1f}%")
        
        return X_baseline_test, X_graphsage_test, y_test, y_train, labeled_df.iloc[test_idx]
        
    except Exception as e:
        logger.error(f"Failed to prepare comparison data: {e}", exc_info=True)
        raise ModelError(f"Failed to prepare comparison data: {e}") from e


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str
) -> Dict[str, float]:
    """Evaluate a single model and return metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model for logging
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info(f"Evaluating {model_name} model...")
    
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        metrics = {
            "model_name": model_name,
            "auc": float(roc_auc_score(y_test, y_pred_proba)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, y_pred))
        }
        
        logger.info(f"  AUC: {metrics['auc']:.4f}")
        logger.info(f"  F1: {metrics['f1']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to evaluate {model_name}: {e}", exc_info=True)
        raise ModelError(f"Failed to evaluate {model_name}: {e}") from e


def compute_improvements(
    baseline_metrics: Dict[str, float],
    graphsage_metrics: Dict[str, float]
) -> Dict[str, float]:
    """Compute percentage improvements from baseline to GraphSAGE.
    
    Args:
        baseline_metrics: Baseline model metrics
        graphsage_metrics: GraphSAGE model metrics
        
    Returns:
        Dictionary with percentage improvements for each metric
    """
    improvements = {}
    
    for metric in ["auc", "f1", "precision", "recall", "accuracy"]:
        baseline_val = baseline_metrics[metric]
        graphsage_val = graphsage_metrics[metric]
        
        if baseline_val > 0:
            improvement = ((graphsage_val - baseline_val) / baseline_val) * 100
        else:
            improvement = 0.0
        
        improvements[metric] = float(improvement)
    
    return improvements


def save_comparison_results(
    baseline_metrics: Dict[str, float],
    graphsage_metrics: Dict[str, float],
    improvements: Dict[str, float],
    dataset_info: Dict[str, Any],
    output_path: str
) -> None:
    """Save comparison results to JSON file.
    
    Args:
        baseline_metrics: Baseline model metrics
        graphsage_metrics: GraphSAGE model metrics
        improvements: Percentage improvements
        dataset_info: Information about the dataset
        output_path: Path to save results
    """
    logger.info(f"Saving comparison results to {output_path}...")
    
    try:
        # Create output directory
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create results dictionary
        results = {
            "baseline_metrics": baseline_metrics,
            "graphsage_metrics": graphsage_metrics,
            "improvements": improvements,
            "dataset_info": dataset_info,
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"✓ Results saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Failed to save results: {e}", exc_info=True)
        raise ModelError(f"Failed to save results: {e}") from e


def print_comparison_summary(
    baseline_metrics: Dict[str, float],
    graphsage_metrics: Dict[str, float],
    improvements: Dict[str, float]
) -> None:
    """Print a formatted comparison summary.
    
    Args:
        baseline_metrics: Baseline model metrics
        graphsage_metrics: GraphSAGE model metrics
        improvements: Percentage improvements
    """
    logger.info("\n" + "=" * 80)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("=" * 80)
    
    # Header
    logger.info(f"{'Metric':<15} {'Baseline':<12} {'GraphSAGE':<12} {'Improvement':<15}")
    logger.info("-" * 80)
    
    # Metrics
    for metric in ["auc", "f1", "precision", "recall", "accuracy"]:
        baseline_val = baseline_metrics[metric]
        graphsage_val = graphsage_metrics[metric]
        improvement = improvements[metric]
        
        logger.info(
            f"{metric.upper():<15} "
            f"{baseline_val:<12.4f} "
            f"{graphsage_val:<12.4f} "
            f"{improvement:+.2f}%"
        )
    
    logger.info("=" * 80)
    
    # Overall assessment
    avg_improvement = np.mean(list(improvements.values()))
    if avg_improvement > 5:
        logger.info(f"✓ GraphSAGE shows significant improvement (avg: {avg_improvement:+.2f}%)")
    elif avg_improvement > 0:
        logger.info(f"✓ GraphSAGE shows modest improvement (avg: {avg_improvement:+.2f}%)")
    else:
        logger.info(f"⚠ GraphSAGE does not improve over baseline (avg: {avg_improvement:+.2f}%)")
    
    logger.info("=" * 80)


def main():
    """Main comparison pipeline."""
    parser = argparse.ArgumentParser(
        description="Compare baseline and GraphSAGE model performance"
    )
    parser.add_argument(
        "--baseline-model",
        type=str,
        default="models/baseline_model.pkl",
        help="Path to baseline model (default: models/baseline_model.pkl)"
    )
    parser.add_argument(
        "--graphsage-model",
        type=str,
        default="models/graphsage_model.pkl",
        help="Path to GraphSAGE model (default: models/graphsage_model.pkl)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/model_comparison.json",
        help="Output path for results (default: results/model_comparison.json)"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size as fraction (default: 0.2)"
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
    
    logger.info("=" * 80)
    logger.info("PitGraph AI - Model Comparison")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  Baseline model: {args.baseline_model}")
    logger.info(f"  GraphSAGE model: {args.graphsage_model}")
    logger.info(f"  Test size: {args.test_size}")
    logger.info(f"  Random state: {args.random_state}")
    logger.info(f"  Output: {args.output}")
    logger.info("=" * 80)
    
    try:
        # Step 1: Load models
        logger.info("\n[1/5] Loading models...")
        baseline_model, graphsage_model = load_models(
            args.baseline_model,
            args.graphsage_model
        )
        
        # Step 2: Prepare comparison data
        logger.info("\n[2/5] Preparing comparison data...")
        with get_gds_client() as gds:
            X_baseline_test, X_graphsage_test, y_test, y_train, metadata = prepare_comparison_data(
                gds,
                test_size=args.test_size,
                random_state=args.random_state
            )
        
        # Step 3: Evaluate baseline model
        logger.info("\n[3/5] Evaluating baseline model...")
        baseline_metrics = evaluate_model(
            baseline_model,
            X_baseline_test,
            y_test,
            "FastRP Baseline"
        )
        
        # Step 4: Evaluate GraphSAGE model
        logger.info("\n[4/5] Evaluating GraphSAGE model...")
        graphsage_metrics = evaluate_model(
            graphsage_model,
            X_graphsage_test,
            y_test,
            "GraphSAGE"
        )
        
        # Step 5: Compute improvements and save results
        logger.info("\n[5/5] Computing improvements and saving results...")
        improvements = compute_improvements(baseline_metrics, graphsage_metrics)
        
        dataset_info = {
            "total_samples": len(y_test) + len(y_train),
            "train_samples": len(y_train),
            "test_samples": len(y_test),
            "positive_rate": float(y_test.mean())
        }
        
        save_comparison_results(
            baseline_metrics,
            graphsage_metrics,
            improvements,
            dataset_info,
            args.output
        )
        
        # Print summary
        print_comparison_summary(baseline_metrics, graphsage_metrics, improvements)
        
        logger.info(f"\n✓ Comparison complete! Results saved to {args.output}")
        
        # Exit with success
        return 0
        
    except ModelError as e:
        logger.error(f"Comparison failed: {e}")
        return 1
        
    except KeyboardInterrupt:
        logger.warning("Comparison interrupted by user")
        return 130
        
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
