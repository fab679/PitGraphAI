#!/usr/bin/env python3
"""FastAPI service for real-time pit stop recommendations.

This service provides REST API endpoints for querying pit stop recommendations,
race statistics, and lap information using the trained ML model and Neo4j data.
"""

import logging
import sys
import time
import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager
from enum import Enum

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from graphdatascience import GraphDataScience

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from db import get_gds_client
from logging_config import setup_logging
from etl.features import extract_lap_features, combine_features, extract_embeddings_from_list
from exceptions import DatabaseError, ModelError, APIError

logger = logging.getLogger(__name__)


# ============================================================================
# Enums
# ============================================================================

class ModelType(str, Enum):
    """Available model types for pit stop prediction."""
    baseline = "baseline"
    graphsage = "graphsage"
    hybrid = "hybrid"


# ============================================================================
# Pydantic Models for Request/Response
# ============================================================================

class PitRecommendation(BaseModel):
    """Pit stop recommendation response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "car_number": 72,
                "lap_number": 14,
                "pit_probability": 0.73,
                "confidence": 0.73,
                "expected_gain": -1.5,
                "reasoning": "High tire degradation detected with favorable track position",
                "model_used": "baseline"
            }
        }
    )
    
    car_number: int = Field(..., description="Car identifier")
    lap_number: int = Field(..., description="Current lap number")
    pit_probability: float = Field(..., ge=0, le=1, description="Probability of beneficial pit stop")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence score")
    expected_gain: Optional[float] = Field(None, description="Expected time gain in seconds (if available)")
    reasoning: Optional[str] = Field(None, description="Explanation of recommendation")
    model_used: str = Field(..., description="Model type used for prediction (baseline, graphsage, or hybrid)")


class LapInfo(BaseModel):
    """Lap information response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "car_number": 72,
                "lap_number": 14,
                "lap_seconds": 125.4,
                "lap_delta": 0.8,
                "tire_age": 12,
                "position": 3,
                "community": 2,
                "centrality": 0.045
            }
        }
    )
    
    car_number: int = Field(..., description="Car identifier")
    lap_number: int = Field(..., description="Lap sequence number")
    lap_seconds: float = Field(..., description="Lap time in seconds")
    lap_delta: Optional[float] = Field(None, description="Time difference from previous lap")
    tire_age: Optional[int] = Field(None, description="Laps since last pit stop")
    position: Optional[int] = Field(None, description="Race position")
    community: Optional[int] = Field(None, description="Performance cluster ID")
    centrality: Optional[float] = Field(None, description="Betweenness centrality score")


class RaceStats(BaseModel):
    """Overall race statistics response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "total_cars": 30,
                "total_laps": 1847,
                "avg_lap_time": 126.3,
                "total_pit_stops": 45,
                "fastest_lap": {
                    "car_number": 42,
                    "lap_number": 8,
                    "lap_seconds": 123.1
                }
            }
        }
    )
    
    total_cars: int = Field(..., description="Number of cars in race")
    total_laps: int = Field(..., description="Total number of laps recorded")
    avg_lap_time: float = Field(..., description="Average lap time in seconds")
    total_pit_stops: int = Field(..., description="Total pit stops detected")
    fastest_lap: Optional[Dict[str, Any]] = Field(None, description="Fastest lap information")


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "neo4j_connected": True,
                "baseline_model_loaded": True,
                "graphsage_model_loaded": True,
                "version": "0.1.0"
            }
        }
    )
    
    status: str = Field(..., description="Service status")
    neo4j_connected: bool = Field(..., description="Neo4j connection status")
    baseline_model_loaded: bool = Field(..., description="Baseline model loaded status")
    graphsage_model_loaded: bool = Field(..., description="GraphSAGE model loaded status")
    version: str = Field(..., description="API version")


class PredictionDetail(BaseModel):
    """Detailed prediction from a single model."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_type": "baseline",
                "probability": 0.73,
                "confidence": 0.73,
                "reasoning": "High tire age (12 laps), degrading pace (+0.8s)"
            }
        }
    )
    
    model_type: str = Field(..., description="Model type used (baseline, graphsage, or hybrid)")
    probability: float = Field(..., ge=0, le=1, description="Pit stop probability")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")
    reasoning: Optional[str] = Field(None, description="Explanation of prediction")


class ComparisonResponse(BaseModel):
    """Model comparison response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "car_number": 72,
                "lap_number": 14,
                "baseline": {
                    "model_type": "baseline",
                    "probability": 0.73,
                    "confidence": 0.73,
                    "reasoning": "High tire age (12 laps)"
                },
                "graphsage": {
                    "model_type": "graphsage",
                    "probability": 0.81,
                    "confidence": 0.81,
                    "reasoning": "High tire age (12 laps)"
                },
                "difference": 0.08,
                "agreement": True,
                "recommendation": "Both models recommend pitting"
            }
        }
    )
    
    car_number: int = Field(..., description="Car identifier")
    lap_number: int = Field(..., description="Lap number")
    baseline: PredictionDetail = Field(..., description="Baseline model prediction")
    graphsage: PredictionDetail = Field(..., description="GraphSAGE model prediction")
    difference: float = Field(..., description="Absolute difference between probabilities")
    agreement: bool = Field(..., description="Whether models agree (difference < 0.1)")
    recommendation: str = Field(..., description="Combined recommendation text")


class ModelMetrics(BaseModel):
    """Metrics for a single model."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "FastRP Baseline",
                "auc": 0.742,
                "f1": 0.689,
                "precision": 0.681,
                "recall": 0.697,
                "accuracy": 0.723
            }
        }
    )
    
    model_name: str = Field(..., description="Model name")
    auc: float = Field(..., description="Area under ROC curve")
    f1: float = Field(..., description="F1 score")
    precision: float = Field(..., description="Precision")
    recall: float = Field(..., description="Recall")
    accuracy: float = Field(..., description="Accuracy")


class ModelMetricsResponse(BaseModel):
    """Model metrics comparison response."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "baseline_metrics": {
                    "model_name": "FastRP Baseline",
                    "auc": 0.742,
                    "f1": 0.689,
                    "precision": 0.681,
                    "recall": 0.697,
                    "accuracy": 0.723
                },
                "graphsage_metrics": {
                    "model_name": "GraphSAGE",
                    "auc": 0.814,
                    "f1": 0.761,
                    "precision": 0.748,
                    "recall": 0.774,
                    "accuracy": 0.789
                },
                "improvements": {
                    "auc": 9.7,
                    "f1": 10.4,
                    "precision": 9.8,
                    "recall": 11.0,
                    "accuracy": 9.1
                },
                "last_updated": "2025-11-13T12:00:00",
                "dataset_info": {
                    "total_samples": 1000,
                    "train_samples": 800,
                    "test_samples": 200
                }
            }
        }
    )
    
    baseline_metrics: ModelMetrics = Field(..., description="Baseline model metrics")
    graphsage_metrics: ModelMetrics = Field(..., description="GraphSAGE model metrics")
    improvements: Dict[str, float] = Field(..., description="Percentage improvements (GraphSAGE vs Baseline)")
    last_updated: str = Field(..., description="Timestamp of last model comparison")
    dataset_info: Optional[Dict[str, Any]] = Field(None, description="Dataset information")


# ============================================================================
# Global State Management
# ============================================================================

class AppState:
    """Application state container."""
    gds_client: Optional[GraphDataScience] = None
    baseline_model: Optional[Any] = None
    graphsage_model: Optional[Any] = None
    baseline_metadata: Optional[Dict[str, Any]] = None
    graphsage_metadata: Optional[Dict[str, Any]] = None


app_state = AppState()


# ============================================================================
# Lifespan Management
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan (startup and shutdown).
    
    Loads the ML model and creates GDS client connection on startup,
    and cleans up resources on shutdown.
    """
    logger.info("=" * 60)
    logger.info("Starting PitGraph AI API Service")
    logger.info("=" * 60)
    
    # Startup: Load models and create GDS client
    try:
        # Load baseline model
        logger.info(f"Loading baseline model from {settings.trained_model_path}...")
        baseline_path = Path(settings.trained_model_path)
        
        if not baseline_path.exists():
            logger.error(f"Baseline model file not found: {baseline_path}")
            raise FileNotFoundError(
                f"Baseline model file not found: {baseline_path}. "
                "Please train the model first using scripts/train_baseline.py"
            )
        
        baseline_package = joblib.load(baseline_path)
        app_state.baseline_model = baseline_package["model"]
        app_state.baseline_metadata = {
            "metrics": baseline_package.get("metrics", {}),
            "feature_names": baseline_package.get("feature_names", []),
            "n_features": baseline_package.get("n_features", 0),
            "model_type": baseline_package.get("model_type", "unknown"),
            "training_date": baseline_package.get("training_date", "unknown")
        }
        
        logger.info(f"✓ Baseline model loaded: {app_state.baseline_metadata['model_type']}")
        logger.info(f"  Features: {app_state.baseline_metadata['n_features']}")
        logger.info(f"  Training date: {app_state.baseline_metadata['training_date']}")
        logger.info(f"  AUC: {app_state.baseline_metadata['metrics'].get('auc', 'N/A')}")
        
        # Load GraphSAGE model (optional)
        graphsage_path = Path("models/graphsage_model.pkl")
        if graphsage_path.exists():
            logger.info(f"Loading GraphSAGE model from {graphsage_path}...")
            try:
                graphsage_package = joblib.load(graphsage_path)
                app_state.graphsage_model = graphsage_package["model"]
                app_state.graphsage_metadata = {
                    "metrics": graphsage_package.get("metrics", {}),
                    "feature_names": graphsage_package.get("feature_names", []),
                    "n_features": graphsage_package.get("n_features", 0),
                    "model_type": graphsage_package.get("model_type", "unknown"),
                    "training_date": graphsage_package.get("training_date", "unknown")
                }
                
                logger.info(f"✓ GraphSAGE model loaded: {app_state.graphsage_metadata['model_type']}")
                logger.info(f"  Features: {app_state.graphsage_metadata['n_features']}")
                logger.info(f"  Training date: {app_state.graphsage_metadata['training_date']}")
                logger.info(f"  AUC: {app_state.graphsage_metadata['metrics'].get('auc', 'N/A')}")
            except Exception as e:
                logger.warning(f"Failed to load GraphSAGE model: {e}")
                logger.warning("GraphSAGE model will not be available")
        else:
            logger.info("GraphSAGE model not found - only baseline model will be available")
            logger.info(f"  To enable GraphSAGE, train it with: python scripts/train_graphsage.py")
        
        # Create GDS client connection
        logger.info("Connecting to Neo4j...")
        gds = GraphDataScience(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            database=settings.neo4j_database
        )
        
        # Verify connection
        gds.run_cypher("RETURN 1 as test")
        app_state.gds_client = gds
        
        logger.info(f"✓ Connected to Neo4j at {settings.neo4j_uri}")
        logger.info("=" * 60)
        logger.info("API Service Ready")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Failed to initialize API service: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown: Clean up resources
    logger.info("Shutting down API service...")
    
    if app_state.gds_client:
        try:
            app_state.gds_client.close()
            logger.info("✓ Neo4j connection closed")
        except Exception as e:
            logger.warning(f"Error closing Neo4j connection: {e}")
    
    logger.info("API service stopped")


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="PitGraph AI API",
    description="Real-time race strategy optimization using graph data science and machine learning",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Custom Exception Handlers
# ============================================================================

@app.exception_handler(DatabaseError)
async def database_error_handler(request: Request, exc: DatabaseError):
    """Handle database connection errors with 503 status."""
    logger.error(f"Database error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "detail": "Neo4j database connection failed. Please try again later.",
            "error": str(exc)
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected errors with 500 status."""
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An unexpected error occurred. Please contact support.",
            "error": str(exc)
        }
    )


# ============================================================================
# Middleware for Request Logging and Timeout
# ============================================================================

@app.middleware("http")
async def log_requests_with_timeout(request: Request, call_next):
    """Log all requests with response time and enforce timeout."""
    start_time = time.time()
    
    try:
        # Set timeout for request processing (5 seconds)
        response = await asyncio.wait_for(
            call_next(request),
            timeout=5.0
        )
        
        # Calculate response time
        response_time = time.time() - start_time
        
        # Log request details
        logger.info(
            f"{request.method} {request.url.path} "
            f"status={response.status_code} "
            f"time={response_time*1000:.2f}ms"
        )
        
        # Add response time header
        response.headers["X-Response-Time"] = f"{response_time*1000:.2f}ms"
        
        return response
        
    except asyncio.TimeoutError:
        response_time = time.time() - start_time
        logger.warning(
            f"{request.method} {request.url.path} "
            f"TIMEOUT after {response_time*1000:.2f}ms"
        )
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "detail": "Request timeout. The operation took too long to complete.",
                "timeout_seconds": 5.0
            }
        )
    
    except Exception as e:
        response_time = time.time() - start_time
        logger.error(
            f"{request.method} {request.url.path} "
            f"ERROR after {response_time*1000:.2f}ms: {e}",
            exc_info=True
        )
        raise


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "PitGraph AI API",
        "version": "0.1.0",
        "description": "Real-time race strategy optimization",
        "endpoints": {
            "health": "/health",
            "recommend": "/recommend?car={car}&lap={lap}",
            "car_laps": "/car/{car_number}/laps",
            "stats": "/stats",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint.
    
    Returns the service health status including Neo4j connection
    and model loading status for both baseline and GraphSAGE models.
    """
    neo4j_connected = False
    
    # Check Neo4j connection
    if app_state.gds_client:
        try:
            app_state.gds_client.run_cypher("RETURN 1 as test")
            neo4j_connected = True
        except Exception as e:
            logger.warning(f"Neo4j health check failed: {e}")
    
    # Check model status
    baseline_loaded = app_state.baseline_model is not None
    graphsage_loaded = app_state.graphsage_model is not None
    
    # Determine overall status
    if neo4j_connected and baseline_loaded:
        overall_status = "healthy"
    elif baseline_loaded:
        overall_status = "degraded"  # Model loaded but Neo4j down
    else:
        overall_status = "unhealthy"
    
    return HealthResponse(
        status=overall_status,
        neo4j_connected=neo4j_connected,
        baseline_model_loaded=baseline_loaded,
        graphsage_model_loaded=graphsage_loaded,
        version="0.1.0"
    )


@app.get("/recommend", response_model=PitRecommendation, tags=["Recommendations"])
async def get_pit_recommendation(
    car: int = Query(..., description="Car number", ge=1),
    lap: int = Query(..., description="Current lap number", ge=1),
    model: ModelType = Query(ModelType.baseline, description="Model type to use (baseline, graphsage, or hybrid)")
):
    """Get pit stop recommendation for a car at a specific lap.
    
    Queries Neo4j for lap features, combines them with graph embeddings,
    and uses the specified ML model to predict pit stop benefit probability.
    
    Args:
        car: Car number (must be >= 1)
        lap: Current lap number (must be >= 1)
        model: Model type to use (baseline, graphsage, or hybrid)
        
    Returns:
        PitRecommendation with probability, confidence, and reasoning
        
    Raises:
        HTTPException 404: If car/lap data not found or embeddings missing
        HTTPException 503: If Neo4j connection fails
        HTTPException 500: If prediction fails
    """
    start_time = time.time()
    
    logger.info(f"Recommendation request: car={car}, lap={lap}, model={model.value}")
    
    # Check if baseline model is loaded
    if app_state.baseline_model is None:
        logger.error("Baseline model not loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Baseline ML model not loaded. Service is not ready."
        )
    
    # Check if GraphSAGE model is needed and loaded
    if model in [ModelType.graphsage, ModelType.hybrid]:
        if app_state.graphsage_model is None:
            logger.error(f"GraphSAGE model requested but not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GraphSAGE model not available. Please train it first using: python scripts/train_graphsage.py"
            )
    
    # Check if GDS client is available
    if app_state.gds_client is None:
        logger.error("Neo4j connection not available")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neo4j connection not available. Service is not ready."
        )
    
    try:
        # Extract lap features from Neo4j
        logger.debug(f"Querying Neo4j for car={car}, lap={lap}")
        
        try:
            lap_df = extract_lap_features(
                app_state.gds_client,
                car_number=car,
                lap_number=lap
            )
        except Exception as db_error:
            logger.error(f"Neo4j query failed: {db_error}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Neo4j connection failed: {str(db_error)}"
            )
        
        # Check if data was found
        if lap_df.empty:
            logger.warning(f"No data found for car={car}, lap={lap}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No data found for car {car} at lap {lap}. "
                       f"Please check if the car/lap exists in the database."
            )
        
        # Select embedding property and model based on model type
        if model == ModelType.baseline:
            embedding_property = "fastRP_emb"
            selected_model = app_state.baseline_model
            model_name = "baseline"
            
            # Check if baseline embeddings are available
            if lap_df[embedding_property].isna().all():
                logger.error(f"No FastRP embeddings found for car={car}, lap={lap}")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="FastRP embeddings not available. Please run GDS pipeline first with: python scripts/train_baseline.py"
                )
        
        elif model == ModelType.graphsage:
            embedding_property = "sage_emb"
            selected_model = app_state.graphsage_model
            model_name = "graphsage"
            
            # Check if GraphSAGE embeddings are available
            if embedding_property not in lap_df.columns or lap_df[embedding_property].isna().all():
                logger.error(f"No GraphSAGE embeddings found for car={car}, lap={lap}")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="GraphSAGE embeddings not available. Please train GraphSAGE first with: python scripts/train_graphsage.py --graph-name laps_graph"
                )
        
        elif model == ModelType.hybrid:
            # Hybrid model uses both embeddings
            model_name = "hybrid"
            
            # Check if both embeddings are available
            if lap_df["fastRP_emb"].isna().all():
                logger.error(f"No FastRP embeddings found for car={car}, lap={lap}")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="FastRP embeddings not available for hybrid model. Please run: python scripts/train_baseline.py"
                )
            
            if "sage_emb" not in lap_df.columns or lap_df["sage_emb"].isna().all():
                logger.error(f"No GraphSAGE embeddings found for car={car}, lap={lap}")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="GraphSAGE embeddings not available for hybrid model. Please run: python scripts/train_graphsage.py --graph-name laps_graph"
                )
        
        # Make prediction based on model type
        logger.debug(f"Computing pit probability using {model_name} model...")
        
        if model == ModelType.hybrid:
            # Hybrid: average predictions from both models
            # Extract baseline embeddings
            baseline_embeddings = extract_embeddings_from_list(lap_df, embedding_col="fastRP_emb")
            X_baseline = combine_features(baseline_embeddings, lap_df)
            baseline_prob = float(app_state.baseline_model.predict_proba(X_baseline)[0, 1])
            
            # Extract GraphSAGE embeddings
            sage_embeddings = extract_embeddings_from_list(lap_df, embedding_col="sage_emb")
            X_sage = combine_features(sage_embeddings, lap_df)
            sage_prob = float(app_state.graphsage_model.predict_proba(X_sage)[0, 1])
            
            # Weighted average (can be tuned)
            pit_probability = (baseline_prob + sage_prob) / 2.0
            
            logger.debug(f"  Baseline: {baseline_prob:.3f}, GraphSAGE: {sage_prob:.3f}, Hybrid: {pit_probability:.3f}")
        
        else:
            # Single model prediction
            embeddings = extract_embeddings_from_list(lap_df, embedding_col=embedding_property)
            X = combine_features(embeddings, lap_df)
            pit_probability = float(selected_model.predict_proba(X)[0, 1])
        
        # Calculate confidence (max of probability and 1-probability)
        confidence = float(max(pit_probability, 1 - pit_probability))
        
        # Get expected gain if available
        expected_gain = None
        if "post_pit_gain" in lap_df.columns and not lap_df["post_pit_gain"].isna().all():
            expected_gain = float(lap_df["post_pit_gain"].iloc[0])
        
        # Generate reasoning based on features
        reasoning = generate_reasoning(lap_df.iloc[0], pit_probability)
        
        # Calculate response time
        response_time = time.time() - start_time
        logger.info(
            f"Recommendation computed: car={car}, lap={lap}, model={model_name}, "
            f"probability={pit_probability:.3f}, time={response_time*1000:.2f}ms"
        )
        
        return PitRecommendation(
            car_number=car,
            lap_number=lap,
            pit_probability=pit_probability,
            confidence=confidence,
            expected_gain=expected_gain,
            reasoning=reasoning,
            model_used=model_name
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/car/{car_number}/laps", response_model=List[LapInfo], tags=["Data"])
async def get_car_laps(car_number: int):
    """Get all laps for a specific car.
    
    Returns detailed information about all laps completed by the specified car,
    including lap times, tire age, position, and graph features.
    
    Args:
        car_number: Car identifier
        
    Returns:
        List of LapInfo objects for all laps
        
    Raises:
        HTTPException 404: If no laps found for car
        HTTPException 503: If Neo4j connection fails
    """
    logger.info(f"Fetching laps for car {car_number}")
    
    # Check if GDS client is available
    if app_state.gds_client is None:
        logger.error("Neo4j connection not available")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neo4j connection not available. Service is not ready."
        )
    
    try:
        # Query Neo4j for all laps for this car
        try:
            lap_df = extract_lap_features(
                app_state.gds_client,
                car_number=car_number
            )
        except Exception as db_error:
            logger.error(f"Neo4j query failed: {db_error}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Neo4j connection failed: {str(db_error)}"
            )
        
        if lap_df.empty:
            logger.warning(f"No laps found for car {car_number}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No laps found for car {car_number}"
            )
        
        # Convert to list of LapInfo objects
        laps = []
        for _, row in lap_df.iterrows():
            lap_info = LapInfo(
                car_number=int(row["car_number"]),
                lap_number=int(row["lap_number"]),
                lap_seconds=float(row["lap_seconds"]),
                lap_delta=float(row["lap_delta"]) if not pd.isna(row.get("lap_delta")) else None,
                tire_age=int(row["tire_age"]) if not pd.isna(row.get("tire_age")) else None,
                position=int(row["position"]) if not pd.isna(row.get("position")) else None,
                community=int(row["community"]) if not pd.isna(row.get("community")) else None,
                centrality=float(row["centrality"]) if not pd.isna(row.get("centrality")) else None
            )
            laps.append(lap_info)
        
        logger.info(f"Retrieved {len(laps)} laps for car {car_number}")
        return laps
        
    except HTTPException:
        raise
        
    except Exception as e:
        logger.error(f"Failed to fetch laps: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch laps: {str(e)}"
        )


@app.get("/stats", response_model=RaceStats, tags=["Data"])
async def get_race_stats():
    """Get overall race statistics.
    
    Returns aggregate statistics about the race including total cars,
    laps, average lap time, pit stops, and fastest lap.
    
    Returns:
        RaceStats with race statistics
        
    Raises:
        HTTPException 503: If Neo4j connection fails
    """
    logger.info("Fetching race statistics")
    
    # Check if GDS client is available
    if app_state.gds_client is None:
        logger.error("Neo4j connection not available")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neo4j connection not available. Service is not ready."
        )
    
    try:
        # Query for overall statistics
        stats_query = """
        MATCH (c:Car)-[:DROVE]->(l:Lap)
        WITH 
            count(DISTINCT c) as total_cars,
            count(l) as total_laps,
            avg(l.lap_seconds) as avg_lap_time
        RETURN total_cars, total_laps, avg_lap_time
        """
        
        try:
            stats_result = app_state.gds_client.run_cypher(stats_query)
        except Exception as db_error:
            logger.error(f"Neo4j query failed: {db_error}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Neo4j connection failed: {str(db_error)}"
            )
        
        if stats_result.empty:
            logger.warning("No race data found")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No race data found in database"
            )
        
        # Query for pit stops
        pit_query = """
        MATCH (ps:PitStop)
        RETURN count(ps) as total_pit_stops
        """
        
        try:
            pit_result = app_state.gds_client.run_cypher(pit_query)
            total_pit_stops = int(pit_result.iloc[0]["total_pit_stops"]) if not pit_result.empty else 0
        except Exception:
            logger.warning("Failed to query pit stops, using 0")
            total_pit_stops = 0
        
        # Query for fastest lap
        fastest_query = """
        MATCH (c:Car)-[:DROVE]->(l:Lap)
        WHERE l.lap_seconds IS NOT NULL
        RETURN c.number as car_number, l.lap_number as lap_number, l.lap_seconds as lap_seconds
        ORDER BY l.lap_seconds ASC
        LIMIT 1
        """
        
        try:
            fastest_result = app_state.gds_client.run_cypher(fastest_query)
        except Exception:
            logger.warning("Failed to query fastest lap")
            fastest_result = pd.DataFrame()
        
        fastest_lap = None
        if not fastest_result.empty:
            fastest_lap = {
                "car_number": int(fastest_result.iloc[0]["car_number"]),
                "lap_number": int(fastest_result.iloc[0]["lap_number"]),
                "lap_seconds": float(fastest_result.iloc[0]["lap_seconds"])
            }
        
        # Build response
        stats = RaceStats(
            total_cars=int(stats_result.iloc[0]["total_cars"]),
            total_laps=int(stats_result.iloc[0]["total_laps"]),
            avg_lap_time=float(stats_result.iloc[0]["avg_lap_time"]),
            total_pit_stops=total_pit_stops,
            fastest_lap=fastest_lap
        )
        
        logger.info(f"Race stats: {stats.total_cars} cars, {stats.total_laps} laps")
        return stats
        
    except HTTPException:
        raise
        
    except Exception as e:
        logger.error(f"Failed to fetch race stats: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch race stats: {str(e)}"
        )


@app.get("/compare", response_model=ComparisonResponse, tags=["Recommendations"])
async def compare_models(
    car: int = Query(..., description="Car number", ge=1),
    lap: int = Query(..., description="Current lap number", ge=1)
):
    """Compare predictions from baseline and GraphSAGE models.
    
    Queries both models for the same car/lap and returns a comparison
    showing the predictions, difference, and whether they agree.
    
    Args:
        car: Car number (must be >= 1)
        lap: Current lap number (must be >= 1)
        
    Returns:
        ComparisonResponse with predictions from both models
        
    Raises:
        HTTPException 404: If car/lap data not found
        HTTPException 503: If both models fail or Neo4j unavailable
        HTTPException 500: If comparison fails
    """
    start_time = time.time()
    
    logger.info(f"Model comparison request: car={car}, lap={lap}")
    
    # Check if both models are loaded
    if app_state.baseline_model is None:
        logger.error("Baseline model not loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Baseline model not loaded. Service is not ready."
        )
    
    if app_state.graphsage_model is None:
        logger.error("GraphSAGE model not loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GraphSAGE model not available. Please train it first using: python scripts/train_graphsage.py"
        )
    
    try:
        # Get predictions from both models
        baseline_result = None
        graphsage_result = None
        baseline_error = None
        graphsage_error = None
        
        # Try baseline model
        try:
            baseline_result = await get_pit_recommendation(car, lap, ModelType.baseline)
        except HTTPException as e:
            baseline_error = str(e.detail)
            logger.warning(f"Baseline model failed: {baseline_error}")
        except Exception as e:
            baseline_error = str(e)
            logger.warning(f"Baseline model failed: {baseline_error}")
        
        # Try GraphSAGE model
        try:
            graphsage_result = await get_pit_recommendation(car, lap, ModelType.graphsage)
        except HTTPException as e:
            graphsage_error = str(e.detail)
            logger.warning(f"GraphSAGE model failed: {graphsage_error}")
        except Exception as e:
            graphsage_error = str(e)
            logger.warning(f"GraphSAGE model failed: {graphsage_error}")
        
        # Check if both models failed
        if baseline_result is None and graphsage_result is None:
            logger.error("Both models failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Both models failed. Baseline: {baseline_error}, GraphSAGE: {graphsage_error}"
            )
        
        # Handle partial results
        if baseline_result is None:
            logger.warning("Baseline model failed, returning GraphSAGE only")
            # Create dummy baseline result
            baseline_detail = PredictionDetail(
                model_type="baseline",
                probability=0.0,
                confidence=0.0,
                reasoning=f"Model failed: {baseline_error}"
            )
            graphsage_detail = PredictionDetail(
                model_type="graphsage",
                probability=graphsage_result.pit_probability,
                confidence=graphsage_result.confidence,
                reasoning=graphsage_result.reasoning
            )
            difference = graphsage_result.pit_probability
            agreement = False
            recommendation = f"Only GraphSAGE available: {'Recommend pitting' if graphsage_result.pit_probability > 0.7 else 'Continue strategy'}"
        
        elif graphsage_result is None:
            logger.warning("GraphSAGE model failed, returning baseline only")
            # Create dummy GraphSAGE result
            baseline_detail = PredictionDetail(
                model_type="baseline",
                probability=baseline_result.pit_probability,
                confidence=baseline_result.confidence,
                reasoning=baseline_result.reasoning
            )
            graphsage_detail = PredictionDetail(
                model_type="graphsage",
                probability=0.0,
                confidence=0.0,
                reasoning=f"Model failed: {graphsage_error}"
            )
            difference = baseline_result.pit_probability
            agreement = False
            recommendation = f"Only baseline available: {'Recommend pitting' if baseline_result.pit_probability > 0.7 else 'Continue strategy'}"
        
        else:
            # Both models succeeded
            baseline_detail = PredictionDetail(
                model_type="baseline",
                probability=baseline_result.pit_probability,
                confidence=baseline_result.confidence,
                reasoning=baseline_result.reasoning
            )
            graphsage_detail = PredictionDetail(
                model_type="graphsage",
                probability=graphsage_result.pit_probability,
                confidence=graphsage_result.confidence,
                reasoning=graphsage_result.reasoning
            )
            
            # Calculate difference and agreement
            difference = abs(baseline_result.pit_probability - graphsage_result.pit_probability)
            agreement = difference < 0.1
            
            # Generate recommendation
            avg_prob = (baseline_result.pit_probability + graphsage_result.pit_probability) / 2
            
            if agreement:
                if avg_prob > 0.7:
                    recommendation = "Both models strongly recommend pitting"
                elif avg_prob > 0.5:
                    recommendation = "Both models suggest considering a pit stop"
                else:
                    recommendation = "Both models recommend continuing current strategy"
            else:
                if baseline_result.pit_probability > graphsage_result.pit_probability:
                    recommendation = f"Models disagree: Baseline suggests pitting ({baseline_result.pit_probability:.2%}), GraphSAGE less certain ({graphsage_result.pit_probability:.2%})"
                else:
                    recommendation = f"Models disagree: GraphSAGE suggests pitting ({graphsage_result.pit_probability:.2%}), Baseline less certain ({baseline_result.pit_probability:.2%})"
        
        # Calculate response time
        response_time = time.time() - start_time
        logger.info(
            f"Comparison completed: car={car}, lap={lap}, "
            f"difference={difference:.3f}, agreement={agreement}, "
            f"time={response_time*1000:.2f}ms"
        )
        
        return ComparisonResponse(
            car_number=car,
            lap_number=lap,
            baseline=baseline_detail,
            graphsage=graphsage_detail,
            difference=difference,
            agreement=agreement,
            recommendation=recommendation
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
        
    except Exception as e:
        logger.error(f"Model comparison failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model comparison failed: {str(e)}"
        )


@app.get("/models/metrics", response_model=ModelMetricsResponse, tags=["Models"])
async def get_model_metrics():
    """Get model performance metrics comparison.
    
    Returns metrics from the most recent model comparison including
    AUC, F1, precision, recall, accuracy for both baseline and GraphSAGE
    models, along with percentage improvements.
    
    Returns:
        ModelMetricsResponse with metrics for both models
        
    Raises:
        HTTPException 404: If comparison results file not found
        HTTPException 500: If failed to load metrics
    """
    logger.info("Model metrics request")
    
    # Default path for comparison results
    results_path = Path("results/model_comparison.json")
    
    try:
        # Check if results file exists
        if not results_path.exists():
            logger.warning(f"Comparison results not found at {results_path}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    "Model comparison results not found. "
                    "Please run model comparison first using: "
                    "python scripts/compare_models.py"
                )
            )
        
        # Load comparison results
        logger.debug(f"Loading comparison results from {results_path}")
        with open(results_path, 'r') as f:
            comparison_data = json.load(f)
        
        # Extract baseline metrics
        baseline_data = comparison_data.get("baseline_metrics", {})
        baseline_metrics = ModelMetrics(
            model_name=baseline_data.get("model_name", "FastRP Baseline"),
            auc=baseline_data.get("auc", 0.0),
            f1=baseline_data.get("f1", 0.0),
            precision=baseline_data.get("precision", 0.0),
            recall=baseline_data.get("recall", 0.0),
            accuracy=baseline_data.get("accuracy", 0.0)
        )
        
        # Extract GraphSAGE metrics
        graphsage_data = comparison_data.get("graphsage_metrics", {})
        graphsage_metrics = ModelMetrics(
            model_name=graphsage_data.get("model_name", "GraphSAGE"),
            auc=graphsage_data.get("auc", 0.0),
            f1=graphsage_data.get("f1", 0.0),
            precision=graphsage_data.get("precision", 0.0),
            recall=graphsage_data.get("recall", 0.0),
            accuracy=graphsage_data.get("accuracy", 0.0)
        )
        
        # Extract improvements
        improvements = comparison_data.get("improvements", {})
        
        # Extract timestamp
        last_updated = comparison_data.get("timestamp", "unknown")
        
        # Extract dataset info
        dataset_info = comparison_data.get("dataset_info", {})
        
        logger.info(
            f"Metrics loaded: Baseline AUC={baseline_metrics.auc:.3f}, "
            f"GraphSAGE AUC={graphsage_metrics.auc:.3f}"
        )
        
        return ModelMetricsResponse(
            baseline_metrics=baseline_metrics,
            graphsage_metrics=graphsage_metrics,
            improvements=improvements,
            last_updated=last_updated,
            dataset_info=dataset_info if dataset_info else None
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse comparison results: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse comparison results: {str(e)}"
        )
        
    except Exception as e:
        logger.error(f"Failed to load model metrics: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model metrics: {str(e)}"
        )


def generate_reasoning(lap_data: pd.Series, probability: float) -> str:
    """Generate human-readable reasoning for recommendation.
    
    Args:
        lap_data: Series with lap features
        probability: Predicted pit probability
        
    Returns:
        Reasoning string explaining the recommendation
    """
    reasons = []
    
    # Tire age factor
    tire_age = lap_data.get("tire_age")
    if tire_age is not None and not pd.isna(tire_age):
        if tire_age > 15:
            reasons.append(f"high tire age ({int(tire_age)} laps)")
        elif tire_age < 5:
            reasons.append(f"fresh tires ({int(tire_age)} laps)")
    
    # Lap delta factor
    lap_delta = lap_data.get("lap_delta")
    if lap_delta is not None and not pd.isna(lap_delta):
        if lap_delta > 1.0:
            reasons.append(f"degrading pace (+{lap_delta:.1f}s)")
        elif lap_delta < -0.5:
            reasons.append(f"improving pace ({lap_delta:.1f}s)")
    
    # Position factor
    position = lap_data.get("position")
    if position is not None and not pd.isna(position):
        if position <= 3:
            reasons.append(f"leading position (P{int(position)})")
        elif position >= 20:
            reasons.append(f"trailing position (P{int(position)})")
    
    # Community factor
    community = lap_data.get("community")
    if community is not None and not pd.isna(community):
        reasons.append(f"performance cluster {int(community)}")
    
    # Build reasoning string
    if probability > 0.7:
        recommendation = "Strong recommendation to pit"
    elif probability > 0.5:
        recommendation = "Consider pitting"
    else:
        recommendation = "Continue current strategy"
    
    if reasons:
        return f"{recommendation}: {', '.join(reasons)}"
    else:
        return recommendation


if __name__ == "__main__":
    import uvicorn
    
    # Setup logging
    setup_logging(level=settings.log_level, force=True)
    
    # Run server
    logger.info(f"Starting server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower()
    )
