#!/usr/bin/env python3
"""GraphSAGE model training script for PitGraph AI.

This script trains a GraphSAGE model using Neo4j GDS, validates graph projections
and features, generates embeddings, and persists the trained model.

Usage:
    python scripts/train_graphsage.py --graph-name laps_graph --model-name pit_sage_model
    python scripts/train_graphsage.py --dry-run  # Validation only
    python scripts/train_graphsage.py --verbose  # Detailed logging
"""

import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
import time

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from graphdatascience import GraphDataScience
import pandas as pd
import numpy as np

from config import settings
from graphsage_config import GraphSAGEConfig
from logging_config import setup_logging
from exceptions import DatabaseError, DataValidationError

logger = logging.getLogger(__name__)


class GraphSAGETrainer:
    """Handles GraphSAGE model training and embedding generation.
    
    This class provides methods for validating graph projections, training
    GraphSAGE models, generating embeddings, and persisting models.
    
    Attributes:
        gds: GraphDataScience client instance
        config: GraphSAGE configuration
        
    Example:
        >>> gds = GraphDataScience("bolt://localhost:7687", auth=("neo4j", "password"))
        >>> config = GraphSAGEConfig()
        >>> trainer = GraphSAGETrainer(gds, config)
        >>> trainer.validate_graph_projection("laps_graph")
        True
    """
    
    def __init__(self, gds: GraphDataScience, config: GraphSAGEConfig):
        """Initialize trainer with GDS client and configuration.
        
        Args:
            gds: GraphDataScience client instance
            config: GraphSAGE configuration
            
        Raises:
            DatabaseError: If GDS connection fails
        """
        self.gds = gds
        self.config = config
        
        # Validate configuration
        try:
            self.config.validate()
            logger.info(f"GraphSAGE trainer initialized with config: {self.config}")
        except AssertionError as e:
            logger.error(f"Invalid configuration: {e}")
            raise ValueError(f"Invalid configuration: {e}")
        
        # Validate GDS connection
        try:
            self.gds.run_cypher("RETURN 1 as test")
            logger.info("✓ Neo4j GDS connection validated")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j GDS: {e}")
            raise DatabaseError(f"Failed to connect to Neo4j GDS: {e}")
    
    def validate_graph_projection(self, graph_name: str) -> bool:
        """Validate that graph projection exists and has required structure.
        
        Checks if the specified graph projection exists in the GDS catalog
        and verifies it has the required node labels and relationships.
        
        Args:
            graph_name: Name of the graph projection
            
        Returns:
            True if validation passes
            
        Raises:
            DataValidationError: If projection doesn't exist or is invalid
            
        Example:
            >>> trainer.validate_graph_projection("laps_graph")
            True
        """
        logger.info(f"Validating graph projection: {graph_name}")
        
        try:
            # Check if projection exists
            graphs = self.gds.graph.list()
            
            if graphs.empty:
                raise DataValidationError("No graph projections found in GDS catalog")
            
            if graph_name not in graphs["graphName"].values:
                available = ", ".join(graphs["graphName"].values)
                raise DataValidationError(
                    f"Graph projection '{graph_name}' not found. "
                    f"Available projections: {available}"
                )
            
            # Get projection details
            graph_info = graphs[graphs["graphName"] == graph_name].iloc[0]
            
            node_count = graph_info["nodeCount"]
            relationship_count = graph_info["relationshipCount"]
            
            logger.info(f"✓ Graph projection '{graph_name}' found")
            logger.info(f"  Nodes: {node_count:,}")
            logger.info(f"  Relationships: {relationship_count:,}")
            
            # Validate minimum size
            if node_count < 10:
                raise DataValidationError(
                    f"Graph too small: {node_count} nodes. Need at least 10 nodes for training."
                )
            
            if relationship_count < 10:
                raise DataValidationError(
                    f"Graph too sparse: {relationship_count} relationships. "
                    f"Need at least 10 relationships for training."
                )
            
            logger.info(f"✓ Graph projection validation passed")
            return True
            
        except Exception as e:
            if isinstance(e, DataValidationError):
                raise
            logger.error(f"Error validating graph projection: {e}")
            raise DatabaseError(f"Error validating graph projection: {e}")
    
    def validate_features(
        self,
        graph_name: str,
        feature_properties: List[str]
    ) -> Dict[str, Any]:
        """Validate that feature properties exist and are numeric.
        
        Checks that all specified feature properties exist on nodes in the
        graph projection, are numeric, and have sufficient non-null values.
        
        Args:
            graph_name: Name of the graph projection
            feature_properties: List of feature property names
            
        Returns:
            Dictionary with feature statistics
            
        Raises:
            DataValidationError: If features are invalid
            
        Example:
            >>> stats = trainer.validate_features("laps_graph", ["lap_seconds", "lap_delta"])
            >>> print(stats["lap_seconds"]["mean"])
            125.4
        """
        logger.info(f"Validating {len(feature_properties)} feature properties")
        
        if not feature_properties:
            raise DataValidationError("No feature properties specified")
        
        feature_stats = {}
        
        try:
            # Query feature statistics
            for prop in feature_properties:
                logger.debug(f"Validating feature: {prop}")
                
                query = f"""
                CALL gds.graph.nodeProperty.stream('{graph_name}', '{prop}')
                YIELD nodeId, propertyValue
                RETURN 
                    count(propertyValue) as count,
                    count(CASE WHEN propertyValue IS NULL THEN 1 END) as null_count,
                    min(propertyValue) as min_value,
                    max(propertyValue) as max_value,
                    avg(propertyValue) as mean_value,
                    stdev(propertyValue) as std_value
                """
                
                try:
                    result = self.gds.run_cypher(query)
                    
                    if result.empty:
                        raise DataValidationError(
                            f"Feature '{prop}' not found in graph projection '{graph_name}'"
                        )
                    
                    stats = result.iloc[0]
                    
                    # Check for null values
                    null_count = stats["null_count"]
                    total_count = stats["count"]
                    null_percentage = (null_count / total_count * 100) if total_count > 0 else 100
                    
                    if null_percentage > 10:
                        raise DataValidationError(
                            f"Feature '{prop}' has {null_percentage:.1f}% null values. "
                            f"Maximum allowed: 10%"
                        )
                    
                    # Check if numeric
                    min_val = stats["min_value"]
                    max_val = stats["max_value"]
                    
                    if min_val is None or max_val is None:
                        raise DataValidationError(
                            f"Feature '{prop}' is not numeric or has all null values"
                        )
                    
                    # Store statistics
                    feature_stats[prop] = {
                        "count": int(total_count),
                        "null_count": int(null_count),
                        "null_percentage": float(null_percentage),
                        "min": float(min_val),
                        "max": float(max_val),
                        "mean": float(stats["mean_value"]),
                        "std": float(stats["std_value"]) if stats["std_value"] else 0.0
                    }
                    
                    logger.info(
                        f"✓ Feature '{prop}': "
                        f"min={min_val:.3f}, max={max_val:.3f}, "
                        f"mean={stats['mean_value']:.3f}, "
                        f"null={null_percentage:.1f}%"
                    )
                    
                except Exception as e:
                    raise DataValidationError(
                        f"Error validating feature '{prop}': {e}"
                    )
            
            logger.info(f"✓ All {len(feature_properties)} features validated")
            return feature_stats
            
        except Exception as e:
            if isinstance(e, DataValidationError):
                raise
            logger.error(f"Error validating features: {e}")
            raise DatabaseError(f"Error validating features: {e}")
    
    def train_model(
        self,
        graph_name: str,
        model_name: str,
        feature_properties: List[str],
        **kwargs
    ) -> Dict[str, Any]:
        """Train GraphSAGE model and return training metrics.
        
        Trains a GraphSAGE model using Neo4j GDS with the specified configuration.
        Logs progress during training and returns comprehensive metrics.
        
        Args:
            graph_name: Name of the graph projection
            model_name: Name for the trained model
            feature_properties: List of feature property names
            **kwargs: Additional hyperparameters (override config)
            
        Returns:
            Dictionary with training metrics
            
        Raises:
            DatabaseError: If training fails
            
        Example:
            >>> metrics = trainer.train_model(
            ...     "laps_graph",
            ...     "pit_sage_model",
            ...     ["lap_seconds", "lap_delta"]
            ... )
            >>> print(f"Training time: {metrics['train_seconds']:.2f}s")
        """
        logger.info("=" * 60)
        logger.info(f"Training GraphSAGE model: {model_name}")
        logger.info("=" * 60)
        
        # Merge config with kwargs
        train_params = {
            "aggregator": kwargs.get("aggregator", self.config.aggregator),
            "activationFunction": kwargs.get("activation_function", self.config.activation_function),
            "embeddingDimension": kwargs.get("embedding_dimension", self.config.embedding_dimension),
            "sampleSizes": kwargs.get("sample_sizes", self.config.sample_sizes),
            "epochs": kwargs.get("epochs", self.config.epochs),
            "learningRate": kwargs.get("learning_rate", self.config.learning_rate),
            "batchSize": kwargs.get("batch_size", self.config.batch_size),
            "tolerance": kwargs.get("tolerance", self.config.tolerance),
            "randomSeed": kwargs.get("random_seed", self.config.random_seed)
        }
        
        logger.info(f"Training parameters:")
        for key, value in train_params.items():
            logger.info(f"  {key}: {value}")
        
        try:
            start_time = time.time()
            
            # Get Graph object from graph name
            logger.info(f"Retrieving graph object for '{graph_name}'...")
            graph = self.gds.graph.get(graph_name)
            
            # Create a subgraph with only Lap nodes for training
            # This is necessary because features only exist on Lap nodes
            logger.info(f"Creating subgraph with Lap nodes only...")
            
            subgraph_name = f"{graph_name}_laps_only"
            
            # Drop existing subgraph if it exists
            try:
                if self.gds.graph.exists(subgraph_name)["exists"]:
                    self.gds.graph.drop(subgraph_name)
                    logger.debug(f"Dropped existing subgraph: {subgraph_name}")
            except Exception:
                pass
            
            # Create subgraph with only Lap nodes
            subgraph_result, subgraph_info = self.gds.beta.graph.project.subgraph(
                subgraph_name,
                graph,
                "n:Lap",  # Only include Lap nodes
                "*"  # Include all relationships between Lap nodes
            )
            
            logger.info(f"Subgraph created: {subgraph_info['nodeCount']} nodes, {subgraph_info['relationshipCount']} relationships")
            
            # Get the subgraph object
            subgraph = self.gds.graph.get(subgraph_name)
            
            # Drop existing model if it exists
            try:
                # Use Cypher to drop the model
                self.gds.run_cypher(f"CALL gds.beta.model.drop('{model_name}')")
                logger.info(f"Dropped existing model: {model_name}")
            except Exception as e:
                # Model doesn't exist or already dropped - that's fine
                logger.debug(f"Model {model_name} doesn't exist or already dropped: {e}")
            
            # Train model on subgraph
            logger.info(f"Starting training on Lap nodes subgraph...")
            
            train_model_result, train_info = self.gds.beta.graphSage.train(
                G=subgraph,
                modelName=model_name,
                featureProperties=feature_properties,
                **train_params
            )
            
            train_time = time.time() - start_time
            
            # Extract metrics safely - handle various possible structures
            model_info = train_info.get("modelInfo", {})
            
            # Try to get node count from various possible locations
            node_count = (
                model_info.get("nodeCount") or 
                subgraph_info.get("nodeCount") or 
                train_info.get("nodeCount") or 
                0
            )
            
            # Try to get embedding dimension from various possible locations
            embedding_dim = (
                model_info.get("embeddingDimension") or
                train_info.get("embeddingDimension") or
                train_params["embeddingDimension"]
            )
            
            # Try to get epochs run
            epochs_run = (
                train_info.get("epochsRun") or
                model_info.get("epochsRun") or
                train_params["epochs"]
            )
            
            metrics = {
                "model_name": model_name,
                "graph_name": graph_name,
                "feature_properties": feature_properties,
                "train_seconds": train_time,
                "train_millis": train_info.get("trainMillis", train_time * 1000),
                "node_count": node_count,
                "embedding_dimension": embedding_dim,
                "epochs_run": epochs_run,
                "configuration": train_params,
                "trained_at": datetime.now().isoformat()
            }
            
            logger.info("=" * 60)
            logger.info("✓ Training completed successfully!")
            logger.info(f"  Time: {train_time:.2f}s")
            logger.info(f"  Nodes: {metrics['node_count']:,}")
            logger.info(f"  Embedding dimension: {metrics['embedding_dimension']}")
            logger.info(f"  Epochs: {metrics['epochs_run']}")
            logger.info("=" * 60)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            raise DatabaseError(f"Training failed: {e}")
    
    def generate_embeddings(
        self,
        graph_name: str,
        model_name: str,
        write_property: str = "sage_emb"
    ) -> int:
        """Generate and write embeddings to Neo4j.
        
        Uses the trained GraphSAGE model to generate embeddings for all nodes
        and writes them back to the Neo4j database.
        
        Args:
            graph_name: Name of the graph projection
            model_name: Name of the trained model
            write_property: Property name for embeddings (default: sage_emb)
            
        Returns:
            Number of nodes with embeddings written
            
        Raises:
            DatabaseError: If embedding generation fails
            
        Example:
            >>> node_count = trainer.generate_embeddings("laps_graph", "pit_sage_model")
            >>> print(f"Generated embeddings for {node_count} nodes")
        """
        logger.info(f"Generating embeddings for graph: {graph_name}")
        logger.info(f"Using model: {model_name}")
        logger.info(f"Writing to property: {write_property}")
        
        try:
            start_time = time.time()
            
            # Use the Lap-only subgraph that was created during training
            subgraph_name = f"{graph_name}_laps_only"
            
            # Check if subgraph exists
            if not self.gds.graph.exists(subgraph_name)["exists"]:
                logger.warning(f"Subgraph '{subgraph_name}' not found, creating it...")
                
                # Get original graph
                graph = self.gds.graph.get(graph_name)
                
                # Create subgraph with only Lap nodes
                subgraph_result, subgraph_info = self.gds.beta.graph.project.subgraph(
                    subgraph_name,
                    graph,
                    "n:Lap",  # Only include Lap nodes
                    "*"  # Include all relationships between Lap nodes
                )
                logger.info(f"Created subgraph: {subgraph_info['nodeCount']} nodes")
            
            # Get the subgraph object
            subgraph = self.gds.graph.get(subgraph_name)
            
            # Write embeddings using the subgraph
            write_result = self.gds.beta.graphSage.write(
                G=subgraph,
                modelName=model_name,
                writeProperty=write_property
            )
            
            write_time = time.time() - start_time
            
            node_count = write_result["nodePropertiesWritten"]
            
            logger.info(f"✓ Embeddings generated in {write_time:.2f}s")
            logger.info(f"  Nodes: {node_count:,}")
            logger.info(f"  Property: {write_property}")
            
            # Add metadata
            metadata_query = f"""
            MATCH (n)
            WHERE n.{write_property} IS NOT NULL
            SET n.sage_model_version = '{model_name}',
                n.sage_trained_at = datetime()
            RETURN count(n) as updated_count
            """
            
            try:
                metadata_result = self.gds.run_cypher(metadata_query)
                updated = metadata_result.iloc[0]["updated_count"]
                logger.info(f"✓ Added metadata to {updated:,} nodes")
            except Exception as e:
                logger.warning(f"Failed to add metadata: {e}")
            
            return node_count
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}", exc_info=True)
            raise DatabaseError(f"Embedding generation failed: {e}")
    
    def save_model(self, model_name: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Persist model to Neo4j GDS catalog and save metadata.
        
        Stores the trained model in the Neo4j GDS catalog and saves
        metadata to a JSON file for reference.
        
        Args:
            model_name: Name of the trained model
            metadata: Optional metadata dictionary
            
        Returns:
            True if save successful
            
        Raises:
            DatabaseError: If save fails
            
        Example:
            >>> trainer.save_model("pit_sage_model", {"version": "1.0"})
            True
        """
        logger.info(f"Saving model: {model_name}")
        
        try:
            # Store model in GDS catalog
            try:
                store_result = self.gds.beta.model.store(
                    modelName=model_name,
                    failIfExists=False
                )
                logger.info(f"✓ Model stored in GDS catalog")
            except Exception as e:
                logger.warning(f"Model may already be stored: {e}")
            
            # Save metadata to file
            if metadata:
                metadata_path = Path("models") / f"{model_name}_metadata.json"
                metadata_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Convert numpy/pandas types to native Python types for JSON serialization
                def convert_to_serializable(obj):
                    """Convert numpy/pandas types to native Python types."""
                    if isinstance(obj, dict):
                        return {k: convert_to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_to_serializable(item) for item in obj]
                    elif isinstance(obj, (np.integer, np.int64, np.int32)):
                        return int(obj)
                    elif isinstance(obj, (np.floating, np.float64, np.float32)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    else:
                        return obj
                
                serializable_metadata = convert_to_serializable(metadata)
                
                with open(metadata_path, "w") as f:
                    json.dump(serializable_metadata, f, indent=2)
                
                logger.info(f"✓ Metadata saved to {metadata_path}")
            
            # Verify model can be loaded
            try:
                models = self.gds.beta.model.list()
                if not models.empty and "modelName" in models.columns:
                    if model_name in models["modelName"].values:
                        logger.info(f"✓ Model verified in catalog")
                        return True
                    else:
                        logger.warning(f"Model not found in catalog after save")
                        return False
                else:
                    logger.info(f"✓ Model saved (catalog verification skipped)")
                    return True
            except Exception as e:
                logger.warning(f"Could not verify model in catalog: {e}")
                logger.info(f"✓ Model saved (catalog verification skipped)")
                return True
                
        except Exception as e:
            logger.error(f"Failed to save model: {e}", exc_info=True)
            raise DatabaseError(f"Failed to save model: {e}")


def parse_args():
    """Parse command-line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Train GraphSAGE model for PitGraph AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with defaults
  python scripts/train_graphsage.py --graph-name laps_graph --model-name pit_sage_model
  
  # Specify features
  python scripts/train_graphsage.py --graph-name laps_graph --model-name pit_sage_model \\
      --features lap_seconds lap_delta tire_age track_temp
  
  # Custom hyperparameters
  python scripts/train_graphsage.py --graph-name laps_graph --model-name pit_sage_model \\
      --embedding-dim 128 --epochs 20 --learning-rate 0.005
  
  # Dry run (validation only)
  python scripts/train_graphsage.py --graph-name laps_graph --dry-run
  
  # Verbose logging
  python scripts/train_graphsage.py --graph-name laps_graph --model-name pit_sage_model --verbose
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--graph-name",
        type=str,
        required=True,
        help="Name of the graph projection in Neo4j GDS"
    )
    
    parser.add_argument(
        "--model-name",
        type=str,
        default="pit_sage_model",
        help="Name for the trained model (default: pit_sage_model)"
    )
    
    # Feature arguments
    parser.add_argument(
        "--features",
        nargs="+",
        default=["lap_seconds", "tire_age"],
        help="Feature properties to use (default: lap_seconds tire_age)"
    )
    
    # Hyperparameters
    parser.add_argument(
        "--embedding-dim",
        type=int,
        help="Embedding dimension (default: from config)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs (default: from config)"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate (default: from config)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size (default: from config)"
    )
    
    parser.add_argument(
        "--aggregator",
        choices=["mean", "pool", "maxpool"],
        help="Aggregator type (default: from config)"
    )
    
    parser.add_argument(
        "--sample-sizes",
        type=str,
        help="Sample sizes as comma-separated values, e.g., '25,10' (default: from config)"
    )
    
    # Flags
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate only, don't train"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding generation (train only)"
    )
    
    return parser.parse_args()


def main():
    """Main entry point for GraphSAGE training script."""
    args = parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else settings.log_level
    setup_logging(level=log_level, force=True)
    
    logger.info("=" * 60)
    logger.info("GraphSAGE Training Script")
    logger.info("=" * 60)
    logger.info(f"Graph: {args.graph_name}")
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Features: {', '.join(args.features)}")
    
    if args.dry_run:
        logger.info("Mode: DRY RUN (validation only)")
    
    try:
        # Load configuration
        config = settings.get_graphsage_config()
        
        # Override with CLI arguments
        if args.embedding_dim:
            config.embedding_dimension = args.embedding_dim
        if args.epochs:
            config.epochs = args.epochs
        if args.learning_rate:
            config.learning_rate = args.learning_rate
        if args.batch_size:
            config.batch_size = args.batch_size
        if args.aggregator:
            config.aggregator = args.aggregator
        if args.sample_sizes:
            config.sample_sizes = [int(x.strip()) for x in args.sample_sizes.split(",")]
        
        logger.info(f"Configuration: {config}")
        
        # Connect to Neo4j GDS
        logger.info(f"Connecting to Neo4j at {settings.neo4j_uri}...")
        gds = GraphDataScience(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            database=settings.neo4j_database
        )
        
        # Create trainer
        trainer = GraphSAGETrainer(gds, config)
        
        # Validate graph projection
        logger.info("\n" + "=" * 60)
        logger.info("Step 1: Validate Graph Projection")
        logger.info("=" * 60)
        trainer.validate_graph_projection(args.graph_name)
        
        # Validate features
        logger.info("\n" + "=" * 60)
        logger.info("Step 2: Validate Features")
        logger.info("=" * 60)
        feature_stats = trainer.validate_features(args.graph_name, args.features)
        
        if args.dry_run:
            logger.info("\n" + "=" * 60)
            logger.info("✓ Dry run complete - validation passed!")
            logger.info("=" * 60)
            return 0
        
        # Train model
        logger.info("\n" + "=" * 60)
        logger.info("Step 3: Train GraphSAGE Model")
        logger.info("=" * 60)
        
        train_metrics = trainer.train_model(
            args.graph_name,
            args.model_name,
            args.features
        )
        
        # Generate embeddings
        if not args.skip_embeddings:
            logger.info("\n" + "=" * 60)
            logger.info("Step 4: Generate Embeddings")
            logger.info("=" * 60)
            
            node_count = trainer.generate_embeddings(
                args.graph_name,
                args.model_name
            )
            
            train_metrics["embeddings_generated"] = node_count
        
        # Save model
        logger.info("\n" + "=" * 60)
        logger.info("Step 5: Save Model")
        logger.info("=" * 60)
        
        metadata = {
            **train_metrics,
            "feature_statistics": feature_stats
        }
        
        trainer.save_model(args.model_name, metadata)
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("✓ Training Complete!")
        logger.info("=" * 60)
        logger.info(f"Model: {args.model_name}")
        logger.info(f"Training time: {train_metrics['train_seconds']:.2f}s")
        logger.info(f"Nodes: {train_metrics['node_count']:,}")
        logger.info(f"Embedding dimension: {train_metrics['embedding_dimension']}")
        logger.info(f"Epochs: {train_metrics['epochs_run']}")
        if not args.skip_embeddings:
            logger.info(f"Embeddings generated: {train_metrics['embeddings_generated']:,}")
        logger.info("=" * 60)
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        return 130
        
    except Exception as e:
        logger.error(f"\nTraining failed: {e}", exc_info=True)
        return 1
    
    finally:
        if 'gds' in locals():
            try:
                gds.close()
                logger.debug("GDS connection closed")
            except:
                pass


if __name__ == "__main__":
    sys.exit(main())
