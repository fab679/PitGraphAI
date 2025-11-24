"""GDS pipeline for graph algorithms and feature engineering.

This module provides functions to create graph projections and execute
Neo4j Graph Data Science algorithms including FastRP embeddings,
Louvain community detection, and betweenness centrality.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from graphdatascience import GraphDataScience

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from exceptions import GDSError

logger = logging.getLogger(__name__)

# Aliases for backward compatibility
GraphProjectionError = GDSError
GDSAlgorithmError = GDSError


def create_graph_projection(
    gds: GraphDataScience,
    projection_name: str = "race_graph",
    drop_existing: bool = True
) -> Dict[str, Any]:
    """Create Neo4j GDS projection for race analysis.
    
    Creates an in-memory graph projection with all node types and relationships
    needed for GDS algorithms. The projection includes Car, Lap, Weather, and
    PitStop nodes with their respective relationships.
    
    Args:
        gds: GraphDataScience client instance
        projection_name: Name for the projection (default: "race_graph")
        drop_existing: Whether to drop existing projection with same name (default: True)
        
    Returns:
        Dictionary with projection statistics including node and relationship counts
        
    Raises:
        GraphProjectionError: If projection creation fails
        
    Example:
        >>> with get_gds_client() as gds:
        ...     stats = create_graph_projection(gds, "race_graph")
        ...     print(f"Created projection with {stats['nodeCount']} nodes")
    """
    logger.info(f"Creating graph projection: {projection_name}")
    
    try:
        # Drop existing projection if requested
        if drop_existing:
            try:
                if gds.graph.exists(projection_name)["exists"]:
                    logger.info(f"Dropping existing projection: {projection_name}")
                    gds.graph.drop(projection_name)
                    logger.debug(f"✓ Dropped existing projection: {projection_name}")
            except Exception as e:
                logger.warning(f"Could not drop projection {projection_name}: {e}")
        
        # Create native projection with all node types, relationships, and properties
        logger.info("Projecting graph with node types: Car, Lap, Weather, PitStop")
        logger.info("Projecting relationships: DROVE, NEXT, OCCURRED_UNDER, MADE_PITSTOP")
        logger.info("Including node properties for GraphSAGE training")
        
        # Define node projection with properties
        # Note: Only include properties that exist in the database
        node_projection = {
            "Car": {
                "properties": ["number"]
            },
            "Lap": {
                "properties": [
                    "lap_number", "lap_seconds", "lap_delta", 
                    "tire_age", "track_temp"
                ]
            },
            "Weather": {
                "properties": ["track_temp"]
            },
            "PitStop": {
                "properties": []
            }
        }
        
        # Define relationship projection
        relationship_projection = ["DROVE", "NEXT", "OCCURRED_UNDER", "MADE_PITSTOP"]
        
        projection_result, result_info = gds.graph.project(
            projection_name,
            node_projection,
            relationship_projection
        )
        
        # Extract statistics from result_info Series
        stats = {
            "graphName": result_info["graphName"],
            "nodeCount": result_info["nodeCount"],
            "relationshipCount": result_info["relationshipCount"],
            "projectMillis": result_info["projectMillis"]
        }
        
        logger.info(
            f"✓ Created projection '{projection_name}': "
            f"{stats['nodeCount']} nodes, "
            f"{stats['relationshipCount']} relationships "
            f"({stats['projectMillis']}ms)"
        )
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to create graph projection: {e}", exc_info=True)
        raise GraphProjectionError(f"Failed to create graph projection: {e}") from e


def compute_fastrp_embeddings(
    gds: GraphDataScience,
    graph_name: str,
    embedding_dimension: int = 64,
    write_property: str = "fastRP_emb"
) -> Dict[str, Any]:
    """Compute FastRP embeddings and write to Lap nodes.
    
    Executes the FastRP (Fast Random Projection) algorithm to generate
    node embeddings that capture graph structure and node similarity.
    Embeddings are written to Lap nodes for use in machine learning models.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the projected graph
        embedding_dimension: Dimension of embedding vectors (default: 64)
        write_property: Property name to write embeddings (default: "fastRP_emb")
        
    Returns:
        Dictionary with embedding computation statistics
        
    Raises:
        GDSAlgorithmError: If FastRP computation fails
        
    Example:
        >>> stats = compute_fastrp_embeddings(gds, "race_graph", embedding_dimension=64)
        >>> print(f"Computed embeddings for {stats['nodePropertiesWritten']} nodes")
    """
    logger.info(
        f"Computing FastRP embeddings (dimension={embedding_dimension}) "
        f"on graph '{graph_name}'"
    )
    
    try:
        # Get the graph object
        graph = gds.graph.get(graph_name)
        
        # Run FastRP algorithm with write mode
        result = gds.fastRP.write(
            graph,
            embeddingDimension=embedding_dimension,
            writeProperty=write_property,
            iterationWeights=[0.0, 1.0, 1.0],
            normalizationStrength=0.0
        )
        
        # Extract statistics
        stats = {
            "nodePropertiesWritten": result.get("nodePropertiesWritten", 0),
            "computeMillis": result.get("computeMillis", 0),
            "writeMillis": result.get("writeMillis", 0),
            "embeddingDimension": embedding_dimension,
            "writeProperty": write_property
        }
        
        logger.info(
            f"✓ Computed FastRP embeddings: "
            f"{stats['nodePropertiesWritten']} nodes, "
            f"{stats['embeddingDimension']}-dimensional "
            f"({stats['computeMillis']}ms compute, {stats['writeMillis']}ms write)"
        )
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to compute FastRP embeddings: {e}", exc_info=True)
        raise GDSAlgorithmError(f"Failed to compute FastRP embeddings: {e}") from e


def compute_louvain_communities(
    gds: GraphDataScience,
    graph_name: str,
    write_property: str = "community"
) -> Dict[str, Any]:
    """Compute Louvain community detection and write to Lap nodes.
    
    Executes the Louvain algorithm to detect communities (clusters) of
    similar laps in the graph. Community IDs are written to Lap nodes.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the projected graph
        write_property: Property name to write community IDs (default: "community")
        
    Returns:
        Dictionary with community detection statistics
        
    Raises:
        GDSAlgorithmError: If Louvain computation fails
        
    Example:
        >>> stats = compute_louvain_communities(gds, "race_graph")
        >>> print(f"Detected {stats['communityCount']} communities")
    """
    logger.info(f"Computing Louvain communities on graph '{graph_name}'")
    
    try:
        # Get the graph object
        graph = gds.graph.get(graph_name)
        
        # Run Louvain algorithm with write mode
        result = gds.louvain.write(
            graph,
            writeProperty=write_property,
            maxLevels=10,
            tolerance=0.0001
        )
        
        # Extract statistics
        stats = {
            "nodePropertiesWritten": result.get("nodePropertiesWritten", 0),
            "communityCount": result.get("communityCount", 0),
            "modularity": result.get("modularity", 0.0),
            "computeMillis": result.get("computeMillis", 0),
            "writeMillis": result.get("writeMillis", 0),
            "writeProperty": write_property
        }
        
        logger.info(
            f"✓ Computed Louvain communities: "
            f"{stats['communityCount']} communities, "
            f"{stats['nodePropertiesWritten']} nodes, "
            f"modularity={stats['modularity']:.4f} "
            f"({stats['computeMillis']}ms compute, {stats['writeMillis']}ms write)"
        )
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to compute Louvain communities: {e}", exc_info=True)
        raise GDSAlgorithmError(f"Failed to compute Louvain communities: {e}") from e


def compute_betweenness_centrality(
    gds: GraphDataScience,
    graph_name: str,
    write_property: str = "centrality",
    sampling_size: int = 100
) -> Dict[str, Any]:
    """Compute betweenness centrality and write to Lap nodes.
    
    Executes the betweenness centrality algorithm to identify influential
    laps in the race progression. Uses sampling for performance on large graphs.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the projected graph
        write_property: Property name to write centrality scores (default: "centrality")
        sampling_size: Number of nodes to sample for computation (default: 100)
        
    Returns:
        Dictionary with centrality computation statistics
        
    Raises:
        GDSAlgorithmError: If centrality computation fails
        
    Example:
        >>> stats = compute_betweenness_centrality(gds, "race_graph", sampling_size=100)
        >>> print(f"Computed centrality for {stats['nodePropertiesWritten']} nodes")
    """
    logger.info(
        f"Computing betweenness centrality (sampling_size={sampling_size}) "
        f"on graph '{graph_name}'"
    )
    
    try:
        # Get the graph object
        graph = gds.graph.get(graph_name)
        
        # Run betweenness centrality with write mode and sampling
        result = gds.betweenness.write(
            graph,
            writeProperty=write_property,
            samplingSize=sampling_size
        )
        
        # Extract statistics
        stats = {
            "nodePropertiesWritten": result.get("nodePropertiesWritten", 0),
            "computeMillis": result.get("computeMillis", 0),
            "writeMillis": result.get("writeMillis", 0),
            "samplingSize": sampling_size,
            "writeProperty": write_property
        }
        
        logger.info(
            f"✓ Computed betweenness centrality: "
            f"{stats['nodePropertiesWritten']} nodes "
            f"({stats['computeMillis']}ms compute, {stats['writeMillis']}ms write)"
        )
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to compute betweenness centrality: {e}", exc_info=True)
        raise GDSAlgorithmError(f"Failed to compute betweenness centrality: {e}") from e


def run_gds_pipeline(
    gds: GraphDataScience,
    projection_name: str = "race_graph",
    embedding_dimension: int = 64,
    drop_existing: bool = True
) -> Dict[str, Any]:
    """Execute full GDS pipeline with all algorithms.
    
    Combines graph projection, FastRP embeddings, Louvain community detection,
    and betweenness centrality into a single unified pipeline. Returns
    comprehensive statistics for all operations.
    
    This is the main entry point for running the complete GDS workflow.
    
    Args:
        gds: GraphDataScience client instance
        projection_name: Name for the graph projection (default: "race_graph")
        embedding_dimension: Dimension for FastRP embeddings (default: 64)
        drop_existing: Whether to drop existing projection (default: True)
        
    Returns:
        Dictionary with comprehensive statistics from all pipeline stages
        
    Raises:
        GraphProjectionError: If projection creation fails
        GDSAlgorithmError: If any algorithm execution fails
        
    Example:
        >>> with get_gds_client() as gds:
        ...     stats = run_gds_pipeline(gds)
        ...     print(f"Pipeline completed in {stats['totalMillis']}ms")
    """
    logger.info("=" * 60)
    logger.info("Starting GDS Pipeline")
    logger.info("=" * 60)
    
    pipeline_stats = {
        "projection": {},
        "fastRP": {},
        "louvain": {},
        "centrality": {},
        "totalMillis": 0,
        "success": False
    }
    
    try:
        # Step 1: Create graph projection
        logger.info("Step 1/4: Creating graph projection...")
        projection_stats = create_graph_projection(
            gds,
            projection_name=projection_name,
            drop_existing=drop_existing
        )
        pipeline_stats["projection"] = projection_stats
        pipeline_stats["totalMillis"] += projection_stats.get("projectMillis", 0)
        
        # Step 2: Compute FastRP embeddings
        logger.info("Step 2/4: Computing FastRP embeddings...")
        fastrp_stats = compute_fastrp_embeddings(
            gds,
            graph_name=projection_name,
            embedding_dimension=embedding_dimension
        )
        pipeline_stats["fastRP"] = fastrp_stats
        pipeline_stats["totalMillis"] += fastrp_stats.get("computeMillis", 0)
        pipeline_stats["totalMillis"] += fastrp_stats.get("writeMillis", 0)
        
        # Step 3: Compute Louvain communities
        logger.info("Step 3/4: Computing Louvain communities...")
        louvain_stats = compute_louvain_communities(
            gds,
            graph_name=projection_name
        )
        pipeline_stats["louvain"] = louvain_stats
        pipeline_stats["totalMillis"] += louvain_stats.get("computeMillis", 0)
        pipeline_stats["totalMillis"] += louvain_stats.get("writeMillis", 0)
        
        # Step 4: Compute betweenness centrality
        logger.info("Step 4/4: Computing betweenness centrality...")
        centrality_stats = compute_betweenness_centrality(
            gds,
            graph_name=projection_name
        )
        pipeline_stats["centrality"] = centrality_stats
        pipeline_stats["totalMillis"] += centrality_stats.get("computeMillis", 0)
        pipeline_stats["totalMillis"] += centrality_stats.get("writeMillis", 0)
        
        # Mark as successful
        pipeline_stats["success"] = True
        
        logger.info("=" * 60)
        logger.info("GDS Pipeline Completed Successfully")
        logger.info("=" * 60)
        logger.info(f"Total execution time: {pipeline_stats['totalMillis']}ms")
        logger.info(f"Nodes processed: {projection_stats['nodeCount']}")
        logger.info(f"Relationships processed: {projection_stats['relationshipCount']}")
        logger.info(f"FastRP embeddings: {fastrp_stats['nodePropertiesWritten']} nodes")
        logger.info(f"Communities detected: {louvain_stats['communityCount']}")
        logger.info(f"Centrality computed: {centrality_stats['nodePropertiesWritten']} nodes")
        logger.info("=" * 60)
        
        return pipeline_stats
        
    except (GraphProjectionError, GDSAlgorithmError) as e:
        logger.error(f"GDS Pipeline failed: {e}")
        pipeline_stats["error"] = str(e)
        raise
        
    except Exception as e:
        logger.error(f"Unexpected error in GDS Pipeline: {e}", exc_info=True)
        pipeline_stats["error"] = str(e)
        raise GDSAlgorithmError(f"Unexpected error in GDS Pipeline: {e}") from e


def drop_graph_projection(
    gds: GraphDataScience,
    projection_name: str
) -> bool:
    """Drop a graph projection if it exists.
    
    Utility function to clean up graph projections.
    
    Args:
        gds: GraphDataScience client instance
        projection_name: Name of the projection to drop
        
    Returns:
        True if projection was dropped, False if it didn't exist
        
    Example:
        >>> dropped = drop_graph_projection(gds, "race_graph")
        >>> print(f"Projection dropped: {dropped}")
    """
    logger.info(f"Attempting to drop projection: {projection_name}")
    
    try:
        if gds.graph.exists(projection_name)["exists"]:
            gds.graph.drop(projection_name)
            logger.info(f"✓ Dropped projection: {projection_name}")
            return True
        else:
            logger.info(f"Projection does not exist: {projection_name}")
            return False
            
    except Exception as e:
        logger.warning(f"Error dropping projection {projection_name}: {e}")
        return False


def list_graph_projections(gds: GraphDataScience) -> Dict[str, Any]:
    """List all existing graph projections.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Dictionary with projection information
        
    Example:
        >>> projections = list_graph_projections(gds)
        >>> for name in projections['names']:
        ...     print(f"Projection: {name}")
    """
    logger.info("Listing graph projections...")
    
    try:
        result = gds.graph.list()
        
        projection_info = {
            "count": len(result),
            "names": result["graphName"].tolist() if not result.empty else [],
            "details": result.to_dict("records") if not result.empty else []
        }
        
        logger.info(f"Found {projection_info['count']} projections: {projection_info['names']}")
        
        return projection_info
        
    except Exception as e:
        logger.error(f"Error listing projections: {e}")
        return {"count": 0, "names": [], "details": []}



def train_graphsage_model(
    gds: GraphDataScience,
    graph_name: str,
    model_name: str = "pit_sage_model",
    feature_properties: Optional[list] = None,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Train GraphSAGE model and write embeddings.
    
    Trains a GraphSAGE model using Neo4j GDS and writes the learned embeddings
    to the graph nodes. This is an optional step that can be added to the
    GDS pipeline for improved embeddings.
    
    Args:
        gds: GraphDataScience client instance
        graph_name: Name of the projected graph
        model_name: Name for the trained model (default: "pit_sage_model")
        feature_properties: List of node properties to use as features
        config: Optional configuration dict with hyperparameters
        
    Returns:
        Dictionary with training and embedding statistics
        
    Raises:
        GDSAlgorithmError: If GraphSAGE training fails
        
    Example:
        >>> stats = train_graphsage_model(
        ...     gds, "race_graph",
        ...     feature_properties=["lap_seconds_norm", "lap_delta_norm"]
        ... )
        >>> print(f"Trained model with {stats['nodeCount']} nodes")
    """
    if feature_properties is None:
        feature_properties = [
            "lap_seconds_norm",
            "lap_delta_norm",
            "tire_age_norm",
            "track_temp_norm",
            "position_norm"
        ]
    
    if config is None:
        config = {
            "aggregator": "mean",
            "activationFunction": "relu",
            "embeddingDimension": 64,
            "sampleSizes": [25, 10],
            "epochs": 10,
            "learningRate": 0.01,
            "batchSize": 128,
            "tolerance": 0.001,
            "randomSeed": 42
        }
    
    logger.info(f"Training GraphSAGE model '{model_name}' on graph '{graph_name}'")
    logger.info(f"Features: {feature_properties}")
    logger.info(f"Configuration: {config}")
    
    try:
        # Get the graph object
        graph = gds.graph.get(graph_name)
        
        # Train GraphSAGE model
        logger.info("Training GraphSAGE model...")
        train_result = gds.beta.graphSage.train(
            G=graph,
            modelName=model_name,
            featureProperties=feature_properties,
            **config
        )
        
        # Extract training statistics
        train_stats = {
            "modelName": model_name,
            "nodeCount": train_result["modelInfo"]["nodeCount"],
            "embeddingDimension": train_result["modelInfo"]["embeddingDimension"],
            "trainMillis": train_result.get("trainMillis", 0),
            "epochsRun": train_result.get("epochsRun", config.get("epochs", 0)),
            "configuration": config
        }
        
        logger.info(
            f"✓ GraphSAGE training completed: "
            f"{train_stats['nodeCount']} nodes, "
            f"{train_stats['embeddingDimension']}-dimensional, "
            f"{train_stats['epochsRun']} epochs "
            f"({train_stats['trainMillis']}ms)"
        )
        
        # Write embeddings to graph
        logger.info("Writing GraphSAGE embeddings...")
        write_result = gds.beta.graphSage.write(
            G=graph,
            modelName=model_name,
            writeProperty="sage_emb"
        )
        
        # Extract write statistics
        write_stats = {
            "nodePropertiesWritten": write_result.get("nodePropertiesWritten", 0),
            "writeMillis": write_result.get("writeMillis", 0),
            "writeProperty": "sage_emb"
        }
        
        logger.info(
            f"✓ GraphSAGE embeddings written: "
            f"{write_stats['nodePropertiesWritten']} nodes "
            f"({write_stats['writeMillis']}ms)"
        )
        
        # Combine statistics
        stats = {
            **train_stats,
            **write_stats,
            "totalMillis": train_stats["trainMillis"] + write_stats["writeMillis"]
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to train GraphSAGE model: {e}", exc_info=True)
        raise GDSAlgorithmError(f"Failed to train GraphSAGE model: {e}") from e


def run_gds_pipeline_with_graphsage(
    gds: GraphDataScience,
    projection_name: str = "race_graph",
    embedding_dimension: int = 64,
    drop_existing: bool = True,
    train_graphsage: bool = True,
    graphsage_features: Optional[list] = None,
    graphsage_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Execute full GDS pipeline including optional GraphSAGE training.
    
    Extended version of run_gds_pipeline() that optionally includes GraphSAGE
    model training after the standard FastRP embeddings. This allows for
    comparison between static (FastRP) and learned (GraphSAGE) embeddings.
    
    Args:
        gds: GraphDataScience client instance
        projection_name: Name for the graph projection (default: "race_graph")
        embedding_dimension: Dimension for FastRP embeddings (default: 64)
        drop_existing: Whether to drop existing projection (default: True)
        train_graphsage: Whether to train GraphSAGE model (default: True)
        graphsage_features: List of features for GraphSAGE (default: normalized features)
        graphsage_config: GraphSAGE hyperparameters (default: standard config)
        
    Returns:
        Dictionary with comprehensive statistics from all pipeline stages
        
    Raises:
        GraphProjectionError: If projection creation fails
        GDSAlgorithmError: If any algorithm execution fails
        
    Example:
        >>> with get_gds_client() as gds:
        ...     stats = run_gds_pipeline_with_graphsage(
        ...         gds,
        ...         train_graphsage=True,
        ...         graphsage_features=["lap_seconds_norm", "lap_delta_norm"]
        ...     )
        ...     print(f"Pipeline with GraphSAGE completed")
    """
    logger.info("=" * 60)
    logger.info("Starting Extended GDS Pipeline")
    if train_graphsage:
        logger.info("(includes GraphSAGE training)")
    logger.info("=" * 60)
    
    # Run standard pipeline first
    pipeline_stats = run_gds_pipeline(
        gds,
        projection_name=projection_name,
        embedding_dimension=embedding_dimension,
        drop_existing=drop_existing
    )
    
    # Optionally train GraphSAGE
    if train_graphsage:
        try:
            logger.info("Step 5/5: Training GraphSAGE model...")
            
            graphsage_stats = train_graphsage_model(
                gds,
                graph_name=projection_name,
                model_name="pit_sage_model",
                feature_properties=graphsage_features,
                config=graphsage_config
            )
            
            pipeline_stats["graphsage"] = graphsage_stats
            pipeline_stats["totalMillis"] += graphsage_stats.get("totalMillis", 0)
            
            logger.info("=" * 60)
            logger.info("Extended GDS Pipeline Completed Successfully")
            logger.info("=" * 60)
            logger.info(f"Total execution time: {pipeline_stats['totalMillis']}ms")
            logger.info(f"FastRP embeddings: {pipeline_stats['fastRP']['nodePropertiesWritten']} nodes")
            logger.info(f"GraphSAGE embeddings: {graphsage_stats['nodePropertiesWritten']} nodes")
            logger.info(f"GraphSAGE model: {graphsage_stats['modelName']}")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"GraphSAGE training failed: {e}")
            logger.warning("Continuing with FastRP embeddings only")
            pipeline_stats["graphsage"] = {"error": str(e), "success": False}
    
    return pipeline_stats
