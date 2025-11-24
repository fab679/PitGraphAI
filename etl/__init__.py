"""ETL pipeline for PitGraph AI race data ingestion.

This package provides functionality for extracting race data from CSV files,
transforming it with feature engineering, and loading it into Neo4j.
"""

from .data_loader import (
    load_race_data,
    validate_data,
    normalize_lap_data,
    normalize_weather_data,
    normalize_results_data,
    DataValidationError
)
from .feature_engineering import (
    compute_lap_delta,
    compute_tire_age,
    detect_pit_stops,
    compute_post_pit_gain,
    engineer_features,
    compute_rolling_statistics
)
from .schema import (
    create_graph_schema,
    verify_schema,
    get_schema_statistics
)
from .nodes import (
    create_car_nodes,
    create_lap_nodes,
    create_weather_nodes,
    create_pitstop_nodes,
    create_all_nodes
)
from .relationships import (
    create_drove_relationships,
    create_next_relationships,
    create_occurred_under_relationships,
    create_made_pitstop_relationships,
    create_all_relationships
)

__all__ = [
    # Data loading
    "load_race_data",
    "validate_data",
    "normalize_lap_data",
    "normalize_weather_data",
    "normalize_results_data",
    "DataValidationError",
    # Feature engineering
    "compute_lap_delta",
    "compute_tire_age",
    "detect_pit_stops",
    "compute_post_pit_gain",
    "engineer_features",
    "compute_rolling_statistics",
    # Schema
    "create_graph_schema",
    "verify_schema",
    "get_schema_statistics",
    # Nodes
    "create_car_nodes",
    "create_lap_nodes",
    "create_weather_nodes",
    "create_pitstop_nodes",
    "create_all_nodes",
    # Relationships
    "create_drove_relationships",
    "create_next_relationships",
    "create_occurred_under_relationships",
    "create_made_pitstop_relationships",
    "create_all_relationships"
]
