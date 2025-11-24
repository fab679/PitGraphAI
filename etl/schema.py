"""Neo4j schema creation and constraint management.

This module provides functions to create and manage the Neo4j graph schema,
including constraints, indexes, and schema validation.
"""

import logging
from typing import Dict, List
from graphdatascience import GraphDataScience

logger = logging.getLogger(__name__)


def create_graph_schema(gds: GraphDataScience, drop_existing: bool = False) -> Dict[str, int]:
    """Create Neo4j schema with constraints and indexes.
    
    Creates all necessary constraints and indexes for the PitGraph AI
    graph schema. This ensures data integrity and query performance.
    
    Schema includes:
    - Car nodes with unique number constraint
    - Lap nodes with composite unique constraint (car_number, lap_number)
    - Indexes on frequently queried properties
    
    Args:
        gds: GraphDataScience client instance
        drop_existing: If True, drop existing constraints before creating (default: False)
        
    Returns:
        Dictionary with counts of created constraints and indexes
        
    Example:
        >>> with get_gds_client() as gds:
        ...     stats = create_graph_schema(gds)
        ...     print(f"Created {stats['constraints']} constraints")
    """
    logger.info("Creating Neo4j graph schema...")
    
    stats = {
        'constraints': 0,
        'indexes': 0,
        'dropped_constraints': 0,
        'dropped_indexes': 0
    }
    
    # Drop existing constraints if requested
    if drop_existing:
        logger.info("Dropping existing constraints and indexes...")
        stats['dropped_constraints'] = _drop_all_constraints(gds)
        stats['dropped_indexes'] = _drop_all_indexes(gds)
    
    # Create constraints
    stats['constraints'] = _create_constraints(gds)
    
    # Create indexes
    stats['indexes'] = _create_indexes(gds)
    
    logger.info(
        f"Schema creation completed: "
        f"{stats['constraints']} constraints, "
        f"{stats['indexes']} indexes"
    )
    
    return stats


def _create_constraints(gds: GraphDataScience) -> int:
    """Create all constraints for the graph schema.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Number of constraints created
    """
    logger.info("Creating constraints...")
    
    constraints = [
        # Car node: unique car number
        {
            'name': 'car_number_unique',
            'query': 'CREATE CONSTRAINT car_number_unique IF NOT EXISTS FOR (c:Car) REQUIRE c.number IS UNIQUE'
        },
        # Lap node: composite unique constraint on car_number and lap_number
        {
            'name': 'lap_id_unique',
            'query': 'CREATE CONSTRAINT lap_id_unique IF NOT EXISTS FOR (l:Lap) REQUIRE (l.car_number, l.lap_number) IS UNIQUE'
        },
        # Weather node: unique timestamp
        {
            'name': 'weather_timestamp_unique',
            'query': 'CREATE CONSTRAINT weather_timestamp_unique IF NOT EXISTS FOR (w:Weather) REQUIRE w.timestamp IS UNIQUE'
        },
        # PitStop node: composite unique constraint
        {
            'name': 'pitstop_id_unique',
            'query': 'CREATE CONSTRAINT pitstop_id_unique IF NOT EXISTS FOR (p:PitStop) REQUIRE (p.car_number, p.lap_number) IS UNIQUE'
        }
    ]
    
    created_count = 0
    
    for constraint in constraints:
        try:
            logger.debug(f"Creating constraint: {constraint['name']}")
            gds.run_cypher(constraint['query'])
            created_count += 1
            logger.info(f"✓ Created constraint: {constraint['name']}")
        except Exception as e:
            # Constraint might already exist
            if 'already exists' in str(e).lower() or 'equivalent' in str(e).lower():
                logger.debug(f"Constraint already exists: {constraint['name']}")
            else:
                logger.warning(f"Failed to create constraint {constraint['name']}: {e}")
    
    return created_count


def _create_indexes(gds: GraphDataScience) -> int:
    """Create all indexes for the graph schema.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Number of indexes created
    """
    logger.info("Creating indexes...")
    
    indexes = [
        # Lap node indexes for query performance
        {
            'name': 'lap_seconds_index',
            'query': 'CREATE INDEX lap_seconds_index IF NOT EXISTS FOR (l:Lap) ON (l.lap_seconds)'
        },
        {
            'name': 'lap_number_index',
            'query': 'CREATE INDEX lap_number_index IF NOT EXISTS FOR (l:Lap) ON (l.lap_number)'
        },
        {
            'name': 'lap_car_number_index',
            'query': 'CREATE INDEX lap_car_number_index IF NOT EXISTS FOR (l:Lap) ON (l.car_number)'
        },
        # Car node index
        {
            'name': 'car_class_index',
            'query': 'CREATE INDEX car_class_index IF NOT EXISTS FOR (c:Car) ON (c.class)'
        },
        # Weather node index
        {
            'name': 'weather_timestamp_index',
            'query': 'CREATE INDEX weather_timestamp_index IF NOT EXISTS FOR (w:Weather) ON (w.timestamp)'
        },
        # PitStop node indexes
        {
            'name': 'pitstop_car_index',
            'query': 'CREATE INDEX pitstop_car_index IF NOT EXISTS FOR (p:PitStop) ON (p.car_number)'
        }
    ]
    
    created_count = 0
    
    for index in indexes:
        try:
            logger.debug(f"Creating index: {index['name']}")
            gds.run_cypher(index['query'])
            created_count += 1
            logger.info(f"✓ Created index: {index['name']}")
        except Exception as e:
            # Index might already exist
            if 'already exists' in str(e).lower() or 'equivalent' in str(e).lower():
                logger.debug(f"Index already exists: {index['name']}")
            else:
                logger.warning(f"Failed to create index {index['name']}: {e}")
    
    return created_count


def _drop_all_constraints(gds: GraphDataScience) -> int:
    """Drop all existing constraints.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Number of constraints dropped
    """
    try:
        # Get list of all constraints
        result = gds.run_cypher("SHOW CONSTRAINTS")
        
        if result.empty:
            logger.info("No existing constraints to drop")
            return 0
        
        dropped_count = 0
        for _, row in result.iterrows():
            constraint_name = row.get('name', None)
            if constraint_name:
                try:
                    gds.run_cypher(f"DROP CONSTRAINT {constraint_name} IF EXISTS")
                    dropped_count += 1
                    logger.debug(f"Dropped constraint: {constraint_name}")
                except Exception as e:
                    logger.warning(f"Failed to drop constraint {constraint_name}: {e}")
        
        logger.info(f"Dropped {dropped_count} constraints")
        return dropped_count
        
    except Exception as e:
        logger.warning(f"Error dropping constraints: {e}")
        return 0


def _drop_all_indexes(gds: GraphDataScience) -> int:
    """Drop all existing indexes.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Number of indexes dropped
    """
    try:
        # Get list of all indexes
        result = gds.run_cypher("SHOW INDEXES")
        
        if result.empty:
            logger.info("No existing indexes to drop")
            return 0
        
        dropped_count = 0
        for _, row in result.iterrows():
            index_name = row.get('name', None)
            index_type = row.get('type', '')
            
            # Skip constraint-backed indexes (they'll be dropped with constraints)
            if 'CONSTRAINT' in index_type.upper():
                continue
            
            if index_name:
                try:
                    gds.run_cypher(f"DROP INDEX {index_name} IF EXISTS")
                    dropped_count += 1
                    logger.debug(f"Dropped index: {index_name}")
                except Exception as e:
                    logger.warning(f"Failed to drop index {index_name}: {e}")
        
        logger.info(f"Dropped {dropped_count} indexes")
        return dropped_count
        
    except Exception as e:
        logger.warning(f"Error dropping indexes: {e}")
        return 0


def verify_schema(gds: GraphDataScience) -> Dict[str, List[str]]:
    """Verify that the schema is correctly created.
    
    Checks that all expected constraints and indexes exist.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Dictionary with lists of existing constraints and indexes
        
    Example:
        >>> schema_info = verify_schema(gds)
        >>> print(f"Constraints: {len(schema_info['constraints'])}")
    """
    logger.info("Verifying schema...")
    
    schema_info = {
        'constraints': [],
        'indexes': []
    }
    
    # Get constraints
    try:
        constraints_result = gds.run_cypher("SHOW CONSTRAINTS")
        if not constraints_result.empty:
            schema_info['constraints'] = constraints_result['name'].tolist()
            logger.info(f"Found {len(schema_info['constraints'])} constraints")
    except Exception as e:
        logger.warning(f"Error getting constraints: {e}")
    
    # Get indexes
    try:
        indexes_result = gds.run_cypher("SHOW INDEXES")
        if not indexes_result.empty:
            # Filter out constraint-backed indexes
            regular_indexes = indexes_result[
                ~indexes_result['type'].str.contains('CONSTRAINT', case=False, na=False)
            ]
            schema_info['indexes'] = regular_indexes['name'].tolist()
            logger.info(f"Found {len(schema_info['indexes'])} indexes")
    except Exception as e:
        logger.warning(f"Error getting indexes: {e}")
    
    return schema_info


def clear_all_data(gds: GraphDataScience, confirm: bool = False) -> int:
    """Clear all nodes and relationships from the database.
    
    WARNING: This will delete ALL data in the database!
    
    Args:
        gds: GraphDataScience client instance
        confirm: Must be True to actually delete data (safety check)
        
    Returns:
        Number of nodes deleted
        
    Example:
        >>> # Be very careful with this!
        >>> deleted = clear_all_data(gds, confirm=True)
    """
    if not confirm:
        logger.warning("clear_all_data called without confirmation - no action taken")
        return 0
    
    logger.warning("CLEARING ALL DATA FROM DATABASE!")
    
    try:
        # Delete all nodes and relationships
        result = gds.run_cypher("MATCH (n) DETACH DELETE n RETURN count(n) as deleted")
        deleted_count = result.iloc[0]['deleted'] if not result.empty else 0
        
        logger.info(f"Deleted {deleted_count} nodes and all relationships")
        return deleted_count
        
    except Exception as e:
        logger.error(f"Error clearing data: {e}")
        raise


def get_schema_statistics(gds: GraphDataScience) -> Dict[str, int]:
    """Get statistics about the current graph schema and data.
    
    Args:
        gds: GraphDataScience client instance
        
    Returns:
        Dictionary with node counts, relationship counts, etc.
    """
    logger.info("Getting schema statistics...")
    
    stats = {}
    
    try:
        # Node counts by label
        node_counts = gds.run_cypher(
            "MATCH (n) RETURN labels(n)[0] as label, count(n) as count"
        )
        for _, row in node_counts.iterrows():
            stats[f"nodes_{row['label']}"] = row['count']
        
        # Total nodes
        total_nodes = gds.run_cypher("MATCH (n) RETURN count(n) as count")
        stats['total_nodes'] = total_nodes.iloc[0]['count']
        
        # Relationship counts by type
        rel_counts = gds.run_cypher(
            "MATCH ()-[r]->() RETURN type(r) as type, count(r) as count"
        )
        for _, row in rel_counts.iterrows():
            stats[f"relationships_{row['type']}"] = row['count']
        
        # Total relationships
        total_rels = gds.run_cypher("MATCH ()-[r]->() RETURN count(r) as count")
        stats['total_relationships'] = total_rels.iloc[0]['count']
        
        logger.info(f"Schema statistics: {stats}")
        
    except Exception as e:
        logger.error(f"Error getting schema statistics: {e}")
    
    return stats
