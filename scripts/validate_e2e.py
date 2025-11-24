#!/usr/bin/env python3
"""End-to-end validation script for PitGraph AI.

This script validates the complete pipeline without pytest:
1. ETL → Load Race 1 data
2. GDS → Run graph algorithms
3. Training → Train baseline model
4. API → Test API endpoints
5. Visualization → Verify visualizations work

Can be run standalone to validate the entire system.
"""

import sys
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import requests

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from db import get_gds_client, test_connection
from logging_config import setup_logging
from scripts.etl_pitgraph import run_etl_pipeline
from scripts.train_baseline import main as train_main

logger = logging.getLogger(__name__)


# ============================================================================
# Validation Functions
# ============================================================================

def validate_neo4j_connection() -> bool:
    """Validate Neo4j connection."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 0: Validating Neo4j Connection")
    logger.info("=" * 80)
    
    try:
        info = test_connection()
        
        if info["status"] != "connected":
            logger.error(f"❌ Neo4j connection failed: {info.get('error')}")
            return False
        
        logger.info(f"✅ Connected to Neo4j {info['neo4j_version']}")
        logger.info(f"   GDS version: {info['gds_version']}")
        logger.info(f"   Database: {info['database']}")
        logger.info(f"   Current nodes: {info['node_count']}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to connect to Neo4j: {e}")
        return False


def validate_test_data(data_dir: str) -> bool:
    """Validate test data exists."""
    logger.info("\n" + "=" * 80)
    logger.info(f"STEP 0.5: Validating Test Data ({data_dir})")
    logger.info("=" * 80)
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.error(f"❌ Data directory not found: {data_dir}")
        return False
    
    # Check for required files
    required_files = [
        "vir_lap_time_R1.csv",
        "R1_vir_telemetry_data.csv"
    ]
    
    missing_files = []
    for filename in required_files:
        if not (data_path / filename).exists():
            missing_files.append(filename)
    
    if missing_files:
        logger.error(f"❌ Missing required files: {missing_files}")
        return False
    
    logger.info(f"✅ Test data directory validated")
    
    return True


def run_etl_validation(data_dir: str) -> Optional[Dict[str, Any]]:
    """Run and validate ETL pipeline."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: ETL Pipeline")
    logger.info("=" * 80)
    
    start_time = time.time()
    
    try:
        stats = run_etl_pipeline(
            data_dir=data_dir,
            clear_existing=True,
            skip_schema=False,
            run_gds=True
        )
        
        elapsed_time = time.time() - start_time
        
        # Verify results
        total_nodes = sum(stats['nodes'].values())
        total_rels = sum(stats['relationships'].values())
        
        logger.info(f"\n✅ ETL Pipeline Completed")
        logger.info(f"   Files loaded: {stats['files_loaded']}")
        logger.info(f"   Nodes created: {total_nodes}")
        logger.info(f"   Relationships created: {total_rels}")
        logger.info(f"   Elapsed time: {elapsed_time:.2f}s")
        
        if 'gds' in stats and 'error' not in stats['gds']:
            logger.info(f"\n   GDS Pipeline:")
            logger.info(f"   - FastRP embeddings: {stats['gds']['fastRP']['nodePropertiesWritten']}")
            logger.info(f"   - Communities: {stats['gds']['louvain']['communityCount']}")
            logger.info(f"   - Centrality: {stats['gds']['centrality']['nodePropertiesWritten']}")
        
        return stats
        
    except Exception as e:
        logger.error(f"❌ ETL Pipeline Failed: {e}", exc_info=True)
        return None


def validate_gds_features() -> bool:
    """Validate GDS features are available."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: GDS Features Validation")
    logger.info("=" * 80)
    
    try:
        with get_gds_client() as gds:
            query = """
            MATCH (l:Lap)
            WHERE l.fastRP_emb IS NOT NULL
              AND l.community IS NOT NULL
              AND l.centrality IS NOT NULL
            RETURN count(l) as count,
                   avg(l.centrality) as avg_centrality,
                   count(DISTINCT l.community) as num_communities
            """
            
            result = gds.run_cypher(query)
            
            if result.empty:
                logger.error("❌ No laps with GDS features found")
                return False
            
            count = result.iloc[0]["count"]
            avg_centrality = result.iloc[0]["avg_centrality"]
            num_communities = result.iloc[0]["num_communities"]
            
            logger.info(f"✅ GDS Features Validated")
            logger.info(f"   Laps with features: {count}")
            logger.info(f"   Average centrality: {avg_centrality:.6f}")
            logger.info(f"   Communities: {num_communities}")
            
            return True
            
    except Exception as e:
        logger.error(f"❌ GDS validation failed: {e}")
        return False


def run_training_validation() -> bool:
    """Run and validate model training."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Model Training")
    logger.info("=" * 80)
    
    try:
        # Import training functions
        from scripts.train_baseline import load_training_data, train_model, evaluate_model, save_model
        from sklearn.model_selection import train_test_split
        from etl.features import get_feature_names
        import pandas as pd
        import joblib
        
        # Load data
        logger.info("Loading training data...")
        X, y, metadata = load_training_data()
        
        logger.info(f"   Training samples: {X.shape[0]}")
        logger.info(f"   Features: {X.shape[1]}")
        logger.info(f"   Positive samples: {y.sum()}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train
        logger.info("\nTraining model...")
        model = train_model(X_train, y_train, random_state=42)
        
        # Evaluate
        logger.info("\nEvaluating model...")
        metrics = evaluate_model(model, X_test, y_test)
        
        logger.info(f"\n✅ Model Training Completed")
        logger.info(f"   AUC: {metrics['auc']:.4f}")
        logger.info(f"   Precision: {metrics['precision']:.4f}")
        logger.info(f"   Recall: {metrics['recall']:.4f}")
        logger.info(f"   F1-Score: {metrics['f1']:.4f}")
        
        # Save model
        feature_names = get_feature_names(embedding_dim=settings.embedding_dimension)
        save_model(model, metrics, feature_names, settings.trained_model_path)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}", exc_info=True)
        return False


def validate_api_service() -> bool:
    """Validate API service is running and functional."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: API Service Validation")
    logger.info("=" * 80)
    
    api_url = f"http://{settings.api_host}:{settings.api_port}"
    
    try:
        # Test health endpoint
        logger.info(f"Testing health endpoint: {api_url}/health")
        response = requests.get(f"{api_url}/health", timeout=5)
        
        if response.status_code != 200:
            logger.error(f"❌ Health check failed: status {response.status_code}")
            return False
        
        health_data = response.json()
        logger.info(f"   Status: {health_data['status']}")
        logger.info(f"   Neo4j connected: {health_data['neo4j_connected']}")
        logger.info(f"   Model loaded: {health_data['model_loaded']}")
        
        if not health_data['neo4j_connected'] or not health_data['model_loaded']:
            logger.error("❌ API service not fully operational")
            return False
        
        # Test recommendation endpoint
        logger.info(f"\nTesting recommendation endpoint...")
        
        # Get a valid car/lap from database
        with get_gds_client() as gds:
            query = """
            MATCH (c:Car)-[:DROVE]->(l:Lap)
            WHERE l.fastRP_emb IS NOT NULL
            RETURN c.number as car_number, l.lap_number as lap_number
            LIMIT 1
            """
            result = gds.run_cypher(query)
            
            if result.empty:
                logger.warning("⚠️  No test data for API validation")
                return True
            
            car_number = int(result.iloc[0]["car_number"])
            lap_number = int(result.iloc[0]["lap_number"])
        
        start_time = time.time()
        response = requests.get(
            f"{api_url}/recommend",
            params={"car": car_number, "lap": lap_number},
            timeout=5
        )
        response_time = (time.time() - start_time) * 1000
        
        if response.status_code != 200:
            logger.error(f"❌ Recommendation failed: status {response.status_code}")
            return False
        
        rec_data = response.json()
        logger.info(f"   Car: {rec_data['car_number']}, Lap: {rec_data['lap_number']}")
        logger.info(f"   Pit probability: {rec_data['pit_probability']:.4f}")
        logger.info(f"   Response time: {response_time:.2f}ms")
        
        # Test stats endpoint
        logger.info(f"\nTesting stats endpoint...")
        response = requests.get(f"{api_url}/stats", timeout=5)
        
        if response.status_code != 200:
            logger.error(f"❌ Stats failed: status {response.status_code}")
            return False
        
        stats_data = response.json()
        logger.info(f"   Total cars: {stats_data['total_cars']}")
        logger.info(f"   Total laps: {stats_data['total_laps']}")
        logger.info(f"   Avg lap time: {stats_data['avg_lap_time']:.2f}s")
        
        logger.info(f"\n✅ API Service Validated")
        
        return True
        
    except requests.exceptions.ConnectionError:
        logger.error(f"❌ Cannot connect to API at {api_url}")
        logger.error("   Please start the API service with: python scripts/serve_api.py")
        return False
        
    except Exception as e:
        logger.error(f"❌ API validation failed: {e}")
        return False


def validate_visualization() -> bool:
    """Validate visualization creation."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: Visualization Validation")
    logger.info("=" * 80)
    
    try:
        from etl.visualization import create_race_flow_visualization, render_visualization
        from neo4j_viz import Layout, Renderer
        
        with get_gds_client() as gds:
            # Check for graph projection
            graphs = gds.graph.list()
            
            if graphs.empty or "race_graph" not in graphs["graphName"].values:
                logger.warning("⚠️  Graph projection 'race_graph' not found")
                logger.warning("   Visualizations may not work without GDS projection")
                return True
            
            logger.info("Creating test visualization...")
            
            VG = create_race_flow_visualization(
                gds,
                "race_graph",
                max_nodes=500  # Small sample for validation
            )
            
            logger.info(f"   Nodes: {len(VG.nodes)}")
            logger.info(f"   Relationships: {len(VG.relationships)}")
            
            # Test rendering
            html = render_visualization(
                VG,
                width="100%",
                height="600px",
                layout=Layout.FORCE_DIRECTED,
                renderer=Renderer.CANVAS
            )
            
            logger.info(f"   HTML size: {len(html.data)} bytes")
            
            logger.info(f"\n✅ Visualization Validated")
            
            return True
            
    except ImportError as e:
        logger.warning(f"⚠️  Visualization libraries not available: {e}")
        logger.warning("   Install with: pip install neo4j-viz[gds,neo4j]")
        return True
        
    except Exception as e:
        logger.error(f"❌ Visualization validation failed: {e}")
        return False


def run_race2_validation() -> bool:
    """Run validation with Race 2 data."""
    logger.info("\n" + "=" * 80)
    logger.info("BONUS: Race 2 Data Validation")
    logger.info("=" * 80)
    
    race2_dir = "data/VIR/Race 2"
    
    if not Path(race2_dir).exists():
        logger.warning(f"⚠️  Race 2 data not found at {race2_dir}")
        return True
    
    try:
        logger.info("Loading Race 2 data...")
        
        stats = run_etl_pipeline(
            data_dir=race2_dir,
            clear_existing=True,
            skip_schema=True,
            run_gds=True
        )
        
        if stats:
            logger.info(f"✅ Race 2 Data Loaded")
            logger.info(f"   Nodes: {sum(stats['nodes'].values())}")
            logger.info(f"   Relationships: {sum(stats['relationships'].values())}")
            return True
        else:
            logger.error("❌ Race 2 loading failed")
            return False
            
    except Exception as e:
        logger.error(f"❌ Race 2 validation failed: {e}")
        return False


# ============================================================================
# Main Validation
# ============================================================================

def main():
    """Run complete end-to-end validation."""
    
    # Setup logging
    setup_logging(level="INFO", force=True)
    
    logger.info("=" * 80)
    logger.info("PitGraph AI - End-to-End Validation")
    logger.info("=" * 80)
    logger.info(f"Neo4j URI: {settings.neo4j_uri}")
    logger.info(f"API: {settings.api_host}:{settings.api_port}")
    logger.info(f"Model: {settings.trained_model_path}")
    logger.info("=" * 80)
    
    results = {}
    
    # Step 0: Prerequisites
    results['neo4j_connection'] = validate_neo4j_connection()
    if not results['neo4j_connection']:
        logger.error("\n❌ VALIDATION FAILED: Cannot connect to Neo4j")
        logger.error("   Please ensure Neo4j is running and configured correctly")
        return 1
    
    results['test_data'] = validate_test_data("data/VIR/Race 1")
    if not results['test_data']:
        logger.error("\n❌ VALIDATION FAILED: Test data not available")
        return 1
    
    # Step 1: ETL Pipeline
    etl_stats = run_etl_validation("data/VIR/Race 1")
    results['etl_pipeline'] = etl_stats is not None
    
    if not results['etl_pipeline']:
        logger.error("\n❌ VALIDATION FAILED: ETL pipeline failed")
        return 1
    
    # Step 2: GDS Features
    results['gds_features'] = validate_gds_features()
    
    # Step 3: Model Training
    results['model_training'] = run_training_validation()
    
    # Step 4: API Service (optional - may not be running)
    results['api_service'] = validate_api_service()
    
    # Step 5: Visualization
    results['visualization'] = validate_visualization()
    
    # Bonus: Race 2 (optional)
    results['race2_data'] = run_race2_validation()
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 80)
    
    for step, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        logger.info(f"{status:10s} {step.replace('_', ' ').title()}")
    
    logger.info("=" * 80)
    
    # Determine overall result
    critical_steps = ['neo4j_connection', 'test_data', 'etl_pipeline', 'gds_features', 'model_training']
    critical_passed = all(results.get(step, False) for step in critical_steps)
    
    if critical_passed:
        logger.info("\n✅ END-TO-END VALIDATION PASSED")
        logger.info("\nAll critical components are working correctly!")
        logger.info("\nNext steps:")
        logger.info("  1. Start API: python scripts/serve_api.py")
        logger.info("  2. Start Dashboard: streamlit run scripts/app_streamlit.py")
        logger.info("  3. Access dashboard at: http://localhost:8501")
        return 0
    else:
        logger.error("\n❌ END-TO-END VALIDATION FAILED")
        logger.error("\nSome critical components failed. Please review the logs above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
