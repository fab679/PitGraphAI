"""ETL pipeline for PitGraph AI race data ingestion.

This script loads race data from CSV files, performs feature engineering,
and loads the data into Neo4j as a graph structure.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from db import get_gds_client
from logging_config import setup_logging, get_logger
from etl.data_loader import (
    load_race_data,
    validate_data,
    normalize_lap_data,
    normalize_weather_data,
    normalize_results_data
)
from etl.feature_engineering import engineer_features, compute_rolling_statistics
from etl.schema import create_graph_schema, verify_schema, get_schema_statistics
from etl.nodes import create_all_nodes
from etl.relationships import create_all_relationships
from etl.gds_pipeline import run_gds_pipeline
from exceptions import DatabaseError, DataValidationError, ETLError, GDSError

logger = get_logger(__name__)

# Aliases for backward compatibility
GraphProjectionError = GDSError
GDSAlgorithmError = GDSError


def run_etl_pipeline(
    data_dir: str,
    clear_existing: bool = False,
    skip_schema: bool = False,
    run_gds: bool = True
) -> Dict[str, any]:
    """Run the complete ETL pipeline.
    
    Args:
        data_dir: Path to directory containing race CSV files
        clear_existing: If True, clear existing data before loading
        skip_schema: If True, skip schema creation (assumes schema exists)
        run_gds: If True, run GDS pipeline after data loading (default: True)
        
    Returns:
        Dictionary with pipeline statistics
        
    Raises:
        DataValidationError: If data validation fails
        DatabaseError: If database operations fail
    """
    logger.info("=" * 80)
    logger.info("Starting PitGraph AI ETL Pipeline")
    logger.info("=" * 80)
    
    stats = {
        'data_dir': data_dir,
        'files_loaded': 0,
        'nodes': {},
        'relationships': {},
        'errors': []
    }
    
    try:
        # Step 1: Load race data from CSV files
        logger.info("\n[1/6] Loading race data from CSV files...")
        data = load_race_data(data_dir)
        stats['files_loaded'] = len(data)
        logger.info(f"✓ Loaded {len(data)} data files")
        
        # Step 2: Validate data
        logger.info("\n[2/6] Validating data...")
        validate_data(data)
        logger.info("✓ Data validation passed")
        
        # Step 3: Normalize and engineer features
        logger.info("\n[3/6] Normalizing data and engineering features...")
        
        # Normalize lap data
        lap_df = normalize_lap_data(data['lap_times'])
        logger.info(f"✓ Normalized {len(lap_df)} lap records")
        
        # Engineer features
        lap_df = engineer_features(lap_df)
        logger.info("✓ Feature engineering completed")
        
        # Add rolling statistics
        lap_df = compute_rolling_statistics(lap_df, window=3)
        logger.info("✓ Rolling statistics computed")
        
        # Normalize weather data
        weather_df = normalize_weather_data(data.get('weather', None))
        if weather_df is not None and not weather_df.empty:
            logger.info(f"✓ Normalized {len(weather_df)} weather records")
        
        # Normalize results data
        results_df = normalize_results_data(data.get('results', None))
        if results_df is not None and not results_df.empty:
            logger.info(f"✓ Normalized {len(results_df)} result records")
        
        # Step 4: Connect to Neo4j and create schema
        logger.info("\n[4/6] Connecting to Neo4j and creating schema...")
        
        with get_gds_client() as gds:
            # Clear existing data if requested
            if clear_existing:
                logger.info("Clearing existing graph data...")
                clear_query = "MATCH (n) DETACH DELETE n"
                gds.run_cypher(clear_query)
                logger.info("✓ Cleared all existing nodes and relationships")
            
            # Create schema if not skipped
            if not skip_schema:
                schema_stats = create_graph_schema(gds, drop_existing=clear_existing)
                logger.info(
                    f"✓ Schema created: {schema_stats['constraints']} constraints, "
                    f"{schema_stats['indexes']} indexes"
                )
            else:
                logger.info("✓ Skipped schema creation (using existing schema)")
            
            # Verify schema
            schema_info = verify_schema(gds)
            logger.info(
                f"✓ Schema verified: {len(schema_info['constraints'])} constraints, "
                f"{len(schema_info['indexes'])} indexes"
            )
            
            # Step 5: Create nodes
            logger.info("\n[5/6] Creating nodes in Neo4j...")
            node_stats = create_all_nodes(gds, lap_df, weather_df, results_df)
            stats['nodes'] = node_stats
            
            total_nodes = sum(node_stats.values())
            logger.info(f"✓ Created {total_nodes} nodes")
            for node_type, count in node_stats.items():
                logger.info(f"  - {node_type}: {count}")
            
            # Step 6: Create relationships
            logger.info("\n[6/6] Creating relationships in Neo4j...")
            rel_stats = create_all_relationships(gds, lap_df, weather_df)
            stats['relationships'] = rel_stats
            
            total_rels = sum(rel_stats.values())
            logger.info(f"✓ Created {total_rels} relationships")
            for rel_type, count in rel_stats.items():
                logger.info(f"  - {rel_type}: {count}")
            
            # Step 7: Run GDS pipeline (optional)
            if run_gds:
                logger.info("\n[7/7] Running GDS pipeline for graph algorithms...")
                try:
                    gds_stats = run_gds_pipeline(
                        gds,
                        projection_name="race_graph",
                        embedding_dimension=64,
                        drop_existing=True
                    )
                    stats['gds'] = gds_stats
                    
                    logger.info("✓ GDS pipeline completed successfully")
                    logger.info(f"  - FastRP embeddings: {gds_stats['fastRP']['nodePropertiesWritten']} nodes")
                    logger.info(f"  - Communities detected: {gds_stats['louvain']['communityCount']}")
                    logger.info(f"  - Centrality computed: {gds_stats['centrality']['nodePropertiesWritten']} nodes")
                    logger.info(f"  - Total GDS time: {gds_stats['totalMillis']}ms")
                    
                except (GraphProjectionError, GDSAlgorithmError) as e:
                    logger.error(f"GDS pipeline failed: {e}")
                    logger.warning("Continuing without GDS features...")
                    stats['gds'] = {'error': str(e)}
            else:
                logger.info("\n[7/7] Skipping GDS pipeline (disabled)")
                stats['gds'] = {'skipped': True}
            
            # Get final statistics
            logger.info("\n" + "=" * 80)
            logger.info("ETL Pipeline Completed Successfully!")
            logger.info("=" * 80)
            
            final_stats = get_schema_statistics(gds)
            logger.info("\nFinal Graph Statistics:")
            logger.info(f"  Total Nodes: {final_stats.get('total_nodes', 0)}")
            logger.info(f"  Total Relationships: {final_stats.get('total_relationships', 0)}")
            
            stats['final_stats'] = final_stats
        
        return stats
        
    except DataValidationError as e:
        logger.error(f"Data validation failed: {e}")
        stats['errors'].append(str(e))
        raise
        
    except DatabaseError as e:
        logger.error(f"Database error: {e}")
        stats['errors'].append(str(e))
        raise
        
    except Exception as e:
        logger.error(f"Unexpected error in ETL pipeline: {e}", exc_info=True)
        stats['errors'].append(str(e))
        raise


def main():
    """Main ETL pipeline execution with CLI interface."""
    parser = argparse.ArgumentParser(
        description="ETL pipeline for PitGraph AI race data ingestion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Load data from Race 1
  python scripts/etl_pitgraph.py --data-dir "data/VIR/Race 1"
  
  # Load data and clear existing graph
  python scripts/etl_pitgraph.py --data-dir "data/VIR/Race 1" --clear
  
  # Load data with debug logging
  python scripts/etl_pitgraph.py --data-dir "data/VIR/Race 1" --log-level DEBUG
        """
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to directory containing race CSV files"
    )
    
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing data and schema before loading"
    )
    
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="Skip schema creation (use existing schema)"
    )
    
    parser.add_argument(
        "--skip-gds",
        action="store_true",
        help="Skip GDS pipeline execution (no graph algorithms)"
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
    
    # Validate data directory
    data_path = Path(args.data_dir)
    if not data_path.exists():
        logger.error(f"Data directory does not exist: {args.data_dir}")
        sys.exit(1)
    
    if not data_path.is_dir():
        logger.error(f"Path is not a directory: {args.data_dir}")
        sys.exit(1)
    
    # Run ETL pipeline
    try:
        stats = run_etl_pipeline(
            data_dir=args.data_dir,
            clear_existing=args.clear,
            skip_schema=args.skip_schema,
            run_gds=not args.skip_gds
        )
        
        logger.info("\n✓ ETL pipeline completed successfully!")
        sys.exit(0)
        
    except Exception as e:
        logger.error(f"\n✗ ETL pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
