#!/usr/bin/env python3
"""Streamlit dashboard for PitGraph AI.

This dashboard provides an interactive interface for real-time race strategy
optimization with pit stop recommendations and model comparisons.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import streamlit as st
import requests
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from logging_config import setup_logging

logger = logging.getLogger(__name__)

# Setup logging
setup_logging(level=settings.log_level, force=True)


# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="PitGraph AI - Pit Stop Recommendations",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# API Helper Functions
# ============================================================================

def get_pit_recommendation(car_number: int, lap_number: int, model: str = "baseline") -> Optional[Dict[str, Any]]:
    """Get pit stop recommendation from API.
    
    Args:
        car_number: Car identifier
        lap_number: Current lap number
        model: Model type to use (baseline, graphsage, or hybrid)
        
    Returns:
        Dictionary with recommendation or None if failed
    """
    try:
        response = requests.get(
            f"http://{settings.api_host}:{settings.api_port}/recommend",
            params={"car": car_number, "lap": lap_number, "model": model},
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            st.error(f"No data found for car {car_number} at lap {lap_number}")
        elif e.response.status_code == 503:
            st.error("Service unavailable. Please ensure Neo4j and API are running.")
        else:
            st.error(f"API error: {e.response.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {settings.api_host}:{settings.api_port}. "
                "Please ensure the API service is running.")
        return None
    except Exception as e:
        logger.error(f"Failed to get recommendation: {e}")
        st.error(f"Failed to get recommendation: {e}")
        return None


def fetch_model_comparison(car_number: int, lap_number: int) -> Optional[Dict[str, Any]]:
    """Fetch model comparison from API.
    
    Args:
        car_number: Car identifier
        lap_number: Current lap number
        
    Returns:
        Dictionary with comparison data or None if failed
    """
    try:
        response = requests.get(
            f"http://{settings.api_host}:{settings.api_port}/compare",
            params={"car": car_number, "lap": lap_number},
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            st.error(f"No data found for car {car_number} at lap {lap_number}")
        elif e.response.status_code == 503:
            st.error("GraphSAGE model not available. Please train it first.")
        else:
            st.error(f"API error: {e.response.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API. Please ensure the API service is running.")
        return None
    except Exception as e:
        logger.error(f"Failed to fetch model comparison: {e}")
        st.error(f"Failed to fetch model comparison: {e}")
        return None


def fetch_model_metrics() -> Optional[Dict[str, Any]]:
    """Fetch model performance metrics from API.
    
    Returns:
        Dictionary with model metrics or None if failed
    """
    try:
        response = requests.get(
            f"http://{settings.api_host}:{settings.api_port}/models/metrics",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return None  # Metrics not generated yet
        else:
            st.error(f"API error: {e.response.text}")
            return None
    except Exception as e:
        logger.error(f"Failed to fetch model metrics: {e}")
        return None


# ============================================================================
# Display Functions
# ============================================================================

def display_recommendation(recommendation: Dict[str, Any]) -> None:
    """Display pit stop recommendation with visual indicators.
    
    Args:
        recommendation: Recommendation data from API
    """
    prob = recommendation["pit_probability"]
    confidence = recommendation["confidence"]
    model_used = recommendation.get("model_used", "unknown")
    
    # Visual indicator based on probability
    if prob > 0.7:
        st.success(f"**Pit Probability:** {prob:.1%}")
        st.success("🟢 **Strong recommendation to PIT**")
    elif prob > 0.5:
        st.warning(f"**Pit Probability:** {prob:.1%}")
        st.warning("🟡 **Consider pitting**")
    else:
        st.info(f"**Pit Probability:** {prob:.1%}")
        st.info("🔵 **Continue current strategy**")
    
    # Metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Confidence", f"{confidence:.1%}")
    with col2:
        if recommendation.get("expected_gain"):
            st.metric("Expected Gain", f"{recommendation['expected_gain']:.2f}s")
        else:
            st.metric("Expected Gain", "N/A")
    
    # Reasoning
    if recommendation.get("reasoning"):
        st.markdown("**Reasoning:**")
        st.caption(recommendation["reasoning"])
    
    # Model used
    st.caption(f"_Model: {model_used}_")


def display_model_comparison(comparison_data: Dict[str, Any]) -> None:
    """Display side-by-side model comparison.
    
    Args:
        comparison_data: Comparison data from API
    """
    # Agreement/Disagreement indicator
    st.markdown("---")
    if comparison_data["agreement"]:
        st.success(f"✅ **Models Agree** (difference: {comparison_data['difference']:.2%})")
    else:
        st.warning(f"⚠️ **Models Disagree** (difference: {comparison_data['difference']:.2%})")
    
    # Recommendation
    st.info(f"**Recommendation:** {comparison_data['recommendation']}")
    
    st.markdown("---")
    
    # Side-by-side comparison
    col_baseline, col_sage = st.columns(2)
    
    with col_baseline:
        st.markdown("### 🔵 FastRP Baseline")
        baseline = comparison_data["baseline"]
        
        prob = baseline["probability"]
        if prob > 0.7:
            st.success(f"**Pit Probability:** {prob:.1%}")
            st.success("🟢 Strong recommendation to pit")
        elif prob > 0.5:
            st.warning(f"**Pit Probability:** {prob:.1%}")
            st.warning("🟡 Consider pitting")
        else:
            st.info(f"**Pit Probability:** {prob:.1%}")
            st.info("🔵 Continue current strategy")
        
        st.metric("Confidence", f"{baseline['confidence']:.1%}")
        
        if baseline.get("reasoning"):
            st.caption(f"**Reasoning:** {baseline['reasoning']}")
    
    with col_sage:
        st.markdown("### 🟢 GraphSAGE")
        sage = comparison_data["graphsage"]
        
        prob = sage["probability"]
        delta = sage["probability"] - baseline["probability"]
        
        if prob > 0.7:
            st.success(f"**Pit Probability:** {prob:.1%}")
            st.success("🟢 Strong recommendation to pit")
        elif prob > 0.5:
            st.warning(f"**Pit Probability:** {prob:.1%}")
            st.warning("🟡 Consider pitting")
        else:
            st.info(f"**Pit Probability:** {prob:.1%}")
            st.info("🔵 Continue current strategy")
        
        st.metric(
            "Confidence",
            f"{sage['confidence']:.1%}",
            delta=f"{delta:+.1%}" if delta != 0 else None
        )
        
        if sage.get("reasoning"):
            st.caption(f"**Reasoning:** {sage['reasoning']}")


def display_model_metrics(metrics_data: Dict[str, Any]) -> None:
    """Display model performance metrics comparison.
    
    Args:
        metrics_data: Metrics data from API
    """
    baseline = metrics_data["baseline_metrics"]
    graphsage = metrics_data["graphsage_metrics"]
    improvements = metrics_data["improvements"]
    
    # Metrics table
    st.subheader("📊 Performance Comparison")
    
    metrics_df = pd.DataFrame([
        {
            "Metric": "AUC",
            "Baseline": f"{baseline['auc']:.3f}",
            "GraphSAGE": f"{graphsage['auc']:.3f}",
            "Improvement": f"{improvements['auc']:+.1f}%"
        },
        {
            "Metric": "F1 Score",
            "Baseline": f"{baseline['f1']:.3f}",
            "GraphSAGE": f"{graphsage['f1']:.3f}",
            "Improvement": f"{improvements['f1']:+.1f}%"
        },
        {
            "Metric": "Precision",
            "Baseline": f"{baseline['precision']:.3f}",
            "GraphSAGE": f"{graphsage['precision']:.3f}",
            "Improvement": f"{improvements['precision']:+.1f}%"
        },
        {
            "Metric": "Recall",
            "Baseline": f"{baseline['recall']:.3f}",
            "GraphSAGE": f"{graphsage['recall']:.3f}",
            "Improvement": f"{improvements['recall']:+.1f}%"
        },
        {
            "Metric": "Accuracy",
            "Baseline": f"{baseline['accuracy']:.3f}",
            "GraphSAGE": f"{graphsage['accuracy']:.3f}",
            "Improvement": f"{improvements['accuracy']:+.1f}%"
        }
    ])
    
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    # Bar chart using Streamlit's built-in charting
    st.subheader("📈 Visual Comparison")
    
    chart_data = pd.DataFrame({
        'Metric': ['AUC', 'F1', 'Precision', 'Recall', 'Accuracy'],
        'Baseline': [baseline['auc'], baseline['f1'], baseline['precision'], baseline['recall'], baseline['accuracy']],
        'GraphSAGE': [graphsage['auc'], graphsage['f1'], graphsage['precision'], graphsage['recall'], graphsage['accuracy']]
    })
    
    st.bar_chart(chart_data.set_index('Metric'), height=400)
    
    # Dataset info
    if metrics_data.get("dataset_info"):
        st.subheader("📋 Dataset Information")
        dataset = metrics_data["dataset_info"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", f"{dataset.get('total_samples', 0):,}")
        with col2:
            st.metric("Train Samples", f"{dataset.get('train_samples', 0):,}")
        with col3:
            st.metric("Test Samples", f"{dataset.get('test_samples', 0):,}")


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main dashboard application."""
    
    # Header
    st.title("🏁 PitGraph AI - Pit Stop Recommendations")
    st.markdown("Real-time race strategy optimization using graph machine learning")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Car and lap selection
        car_number = st.number_input(
            "Car Number",
            min_value=1,
            max_value=999,
            value=72,
            step=1,
            help="Enter the car number to analyze"
        )
        
        lap_number = st.number_input(
            "Lap Number",
            min_value=1,
            max_value=200,
            value=14,
            step=1,
            help="Enter the current lap number"
        )
        
        # Model selection
        model_type = st.selectbox(
            "Model Type",
            options=["baseline", "graphsage", "hybrid"],
            index=0,
            help="Select which model to use for predictions:\n"
                 "• baseline: FastRP embeddings (fast, reliable)\n"
                 "• graphsage: GraphSAGE embeddings (better accuracy)\n"
                 "• hybrid: Average of both models"
        )
        
        st.markdown("---")
        
        # Action buttons
        get_recommendation_btn = st.button(
            "🎯 Get Recommendation",
            type="primary",
            use_container_width=True
        )
        
        compare_models_btn = st.button(
            "🔬 Compare Models",
            use_container_width=True
        )
        
        st.markdown("---")
        
        # Info
        st.caption("**API Status**")
        try:
            response = requests.get(f"http://{settings.api_host}:{settings.api_port}/health", timeout=2)
            if response.status_code == 200:
                st.success("✓ Connected")
            else:
                st.error("✗ Disconnected")
        except:
            st.error("✗ Disconnected")
    
    # Main content area
    if get_recommendation_btn:
        st.header(f"🎯 Recommendation for Car {car_number}, Lap {lap_number}")
        st.markdown(f"_Using {model_type.upper()} model_")
        
        with st.spinner(f"Computing recommendation using {model_type} model..."):
            recommendation = get_pit_recommendation(car_number, lap_number, model_type)
        
        if recommendation:
            display_recommendation(recommendation)
        else:
            st.error("Failed to get recommendation. Please check the logs and ensure the API is running.")
    
    elif compare_models_btn:
        st.header(f"🔬 Model Comparison for Car {car_number}, Lap {lap_number}")
        
        with st.spinner("Comparing models..."):
            comparison_data = fetch_model_comparison(car_number, lap_number)
        
        if comparison_data:
            display_model_comparison(comparison_data)
        else:
            st.error("Failed to fetch model comparison. Please ensure both models are trained and the API is running.")
    
    else:
        # Welcome screen
        st.info("👈 **Get Started:** Configure car and lap number in the sidebar, then click a button to get recommendations or compare models.")
        
        # Show model metrics if available
        st.markdown("---")
        st.header("📊 Model Performance Metrics")
        
        metrics_data = fetch_model_metrics()
        
        if metrics_data:
            display_model_metrics(metrics_data)
        else:
            st.info(
                "Model performance metrics have not been generated yet. "
                "Please run the model comparison script to evaluate both models:\n\n"
                "```bash\n"
                "python scripts/compare_models.py --output results/model_comparison.json\n"
                "```"
            )
    
    # Footer
    st.markdown("---")
    st.caption("PitGraph AI © 2025 | Powered by Neo4j GDS and GraphSAGE")


if __name__ == "__main__":
    main()
