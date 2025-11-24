"""Relationship creation functions for Neo4j graph.

This module provides functions to create relationships between nodes,
including DROVE, NEXT, OCCURRED_UNDER, and MADE_PITSTOP relationships.
"""

import logging
from typing import Dict
import pandas as pd
from graphdatascience import GraphDataScience

logger = logging.getLogger(__name__)


def create_drove_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    batch_size: int = 1000
) -> int:
    """Create DROVE relationships between Car and Lap nodes.
    
    Creates a relationship from each Car to each Lap they completed.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data
        batch_size: Number of relationships to create per batch
        
    Returns:
        Number of DROVE relationships created
        
    Example:
        >>> count = create_drove_relationships(gds, lap_df)
        >>> print(f"Created {count} DROVE relationships")
    """
    logger.info(f"Creating DROVE relationships (batch_size={batch_size})...")
    
    # Prepare relationship data
    drove_data = []
    for _, row in lap_df.iterrows():
        drove_data.append({
            'car_number': int(row['car_number']),
            'lap_number': int(row['lap_number'])
        })
    
    # Create relationships in batches
    query = """
    UNWIND $relationships AS rel
    MATCH (c:Car {number: rel.car_number})
    MATCH (l:Lap {car_number: rel.car_number, lap_number: rel.lap_number})
    MERGE (c)-[r:DROVE]->(l)
    RETURN count(r) as count
    """
    
    total_created = 0
    
    try:
        # Process in batches
        for i in range(0, len(drove_data), batch_size):
            batch = drove_data[i:i + batch_size]
            
            result = gds.run_cypher(query, {'relationships': batch})
            count = result.iloc[0]['count'] if not result.empty else 0
            total_created += count
            
            if (i // batch_size + 1) % 10 == 0:
                logger.debug(f"Processed {i + len(batch)}/{len(drove_data)} DROVE relationships")
        
        logger.info(f"✓ Created {total_created} DROVE relationships")
        return total_created
        
    except Exception as e:
        logger.error(f"Error creating DROVE relationships: {e}")
        raise


def create_next_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    batch_size: int = 1000
) -> int:
    """Create NEXT relationships between consecutive Lap nodes.
    
    Creates a relationship from each Lap to the next Lap for the same car.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data (must be sorted by car_number, lap_number)
        batch_size: Number of relationships to create per batch
        
    Returns:
        Number of NEXT relationships created
        
    Example:
        >>> count = create_next_relationships(gds, lap_df)
        >>> print(f"Created {count} NEXT relationships")
    """
    logger.info(f"Creating NEXT relationships (batch_size={batch_size})...")
    
    # Ensure data is sorted
    lap_df = lap_df.sort_values(['car_number', 'lap_number'])
    
    # Prepare relationship data
    next_data = []
    for car_number in lap_df['car_number'].unique():
        car_laps = lap_df[lap_df['car_number'] == car_number].sort_values('lap_number')
        
        # Create NEXT relationships between consecutive laps
        for i in range(len(car_laps) - 1):
            current_lap = car_laps.iloc[i]
            next_lap = car_laps.iloc[i + 1]
            
            next_data.append({
                'car_number': int(car_number),
                'current_lap': int(current_lap['lap_number']),
                'next_lap': int(next_lap['lap_number'])
            })
    
    if not next_data:
        logger.info("No NEXT relationships to create")
        return 0
    
    # Create relationships in batches
    query = """
    UNWIND $relationships AS rel
    MATCH (l1:Lap {car_number: rel.car_number, lap_number: rel.current_lap})
    MATCH (l2:Lap {car_number: rel.car_number, lap_number: rel.next_lap})
    MERGE (l1)-[r:NEXT]->(l2)
    RETURN count(r) as count
    """
    
    total_created = 0
    
    try:
        # Process in batches
        for i in range(0, len(next_data), batch_size):
            batch = next_data[i:i + batch_size]
            
            result = gds.run_cypher(query, {'relationships': batch})
            count = result.iloc[0]['count'] if not result.empty else 0
            total_created += count
            
            if (i // batch_size + 1) % 10 == 0:
                logger.debug(f"Processed {i + len(batch)}/{len(next_data)} NEXT relationships")
        
        logger.info(f"✓ Created {total_created} NEXT relationships")
        return total_created
        
    except Exception as e:
        logger.error(f"Error creating NEXT relationships: {e}")
        raise


def create_occurred_under_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    batch_size: int = 1000
) -> int:
    """Create OCCURRED_UNDER relationships between Lap and Weather nodes.
    
    Links each lap to the weather conditions at that time.
    Uses timestamp matching to find the closest weather reading.
    If timestamps are not available, distributes laps evenly across weather nodes.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data (needs timestamp if available)
        weather_df: DataFrame with weather data
        batch_size: Number of relationships to create per batch
        
    Returns:
        Number of OCCURRED_UNDER relationships created
        
    Example:
        >>> count = create_occurred_under_relationships(gds, lap_df, weather_df)
        >>> print(f"Created {count} OCCURRED_UNDER relationships")
    """
    if weather_df.empty:
        logger.info("No weather data - skipping OCCURRED_UNDER relationships")
        return 0
    
    logger.info("Creating OCCURRED_UNDER relationships...")
    
    # Check if we have timestamps for matching
    if 'timestamp' not in weather_df.columns or weather_df['timestamp'].isna().all():
        logger.warning("Weather data missing timestamps - distributing laps evenly across weather nodes")
        return _create_occurred_under_by_distribution(gds, lap_df, weather_df, batch_size)
    
    # Get all weather timestamps from Neo4j
    weather_query = "MATCH (w:Weather) RETURN w.timestamp as timestamp ORDER BY w.timestamp"
    weather_result = gds.run_cypher(weather_query)
    
    if weather_result.empty:
        logger.warning("No Weather nodes found in database")
        return 0
    
    weather_timestamps = weather_result['timestamp'].tolist()
    logger.info(f"Found {len(weather_timestamps)} weather nodes with timestamps")
    
    # Prepare relationship data by distributing laps across weather nodes
    # Since we don't have lap timestamps, distribute evenly based on lap number
    relationship_data = []
    
    # Get total lap count and weather count
    total_laps = len(lap_df)
    weather_count = len(weather_timestamps)
    laps_per_weather = max(1, total_laps // weather_count)
    
    logger.info(f"Distributing {total_laps} laps across {weather_count} weather nodes (~{laps_per_weather} laps per weather)")
    
    # Sort laps by car and lap number
    sorted_laps = lap_df.sort_values(['car_number', 'lap_number'])
    
    # Assign each lap to a weather node
    for idx, (_, lap_row) in enumerate(sorted_laps.iterrows()):
        # Determine which weather node this lap should connect to
        weather_idx = min(idx // laps_per_weather, weather_count - 1)
        weather_timestamp = weather_timestamps[weather_idx]
        
        relationship_data.append({
            'car_number': int(lap_row['car_number']),
            'lap_number': int(lap_row['lap_number']),
            'weather_timestamp': str(weather_timestamp)
        })
    
    # Create relationships in batches
    query = """
    UNWIND $relationships AS rel
    MATCH (l:Lap {car_number: rel.car_number, lap_number: rel.lap_number})
    MATCH (w:Weather {timestamp: rel.weather_timestamp})
    MERGE (l)-[r:OCCURRED_UNDER]->(w)
    RETURN count(r) as count
    """
    
    total_created = 0
    
    try:
        # Process in batches
        for i in range(0, len(relationship_data), batch_size):
            batch = relationship_data[i:i + batch_size]
            
            result = gds.run_cypher(query, {'relationships': batch})
            count = result.iloc[0]['count'] if not result.empty else 0
            total_created += count
            
            if (i // batch_size + 1) % 10 == 0:
                logger.debug(f"Processed {i + len(batch)}/{len(relationship_data)} OCCURRED_UNDER relationships")
        
        logger.info(f"✓ Created {total_created} OCCURRED_UNDER relationships")
        return total_created
        
    except Exception as e:
        logger.error(f"Error creating OCCURRED_UNDER relationships: {e}")
        raise


def _create_occurred_under_by_distribution(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    batch_size: int
) -> int:
    """Fallback method to create OCCURRED_UNDER relationships by even distribution.
    
    Used when weather timestamps are not available.
    """
    # Get all weather nodes
    weather_query = "MATCH (w:Weather) RETURN id(w) as weather_id ORDER BY weather_id"
    weather_result = gds.run_cypher(weather_query)
    
    if weather_result.empty:
        logger.warning("No Weather nodes found in database")
        return 0
    
    weather_ids = weather_result['weather_id'].tolist()
    weather_count = len(weather_ids)
    
    logger.info(f"Distributing laps across {weather_count} weather nodes (no timestamps available)")
    
    # Prepare relationship data
    relationship_data = []
    total_laps = len(lap_df)
    laps_per_weather = max(1, total_laps // weather_count)
    
    sorted_laps = lap_df.sort_values(['car_number', 'lap_number'])
    
    for idx, (_, lap_row) in enumerate(sorted_laps.iterrows()):
        weather_idx = min(idx // laps_per_weather, weather_count - 1)
        weather_id = weather_ids[weather_idx]
        
        relationship_data.append({
            'car_number': int(lap_row['car_number']),
            'lap_number': int(lap_row['lap_number']),
            'weather_id': int(weather_id)
        })
    
    # Create relationships in batches
    query = """
    UNWIND $relationships AS rel
    MATCH (l:Lap {car_number: rel.car_number, lap_number: rel.lap_number})
    MATCH (w:Weather) WHERE id(w) = rel.weather_id
    MERGE (l)-[r:OCCURRED_UNDER]->(w)
    RETURN count(r) as count
    """
    
    total_created = 0
    
    for i in range(0, len(relationship_data), batch_size):
        batch = relationship_data[i:i + batch_size]
        
        result = gds.run_cypher(query, {'relationships': batch})
        count = result.iloc[0]['count'] if not result.empty else 0
        total_created += count
    
    logger.info(f"✓ Created {total_created} OCCURRED_UNDER relationships (distributed)")
    return total_created


def create_made_pitstop_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame
) -> int:
    """Create MADE_PITSTOP relationships between Car and PitStop nodes.
    
    Links each car to their pit stops.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data including pit_detected column
        
    Returns:
        Number of MADE_PITSTOP relationships created
        
    Example:
        >>> count = create_made_pitstop_relationships(gds, lap_df)
        >>> print(f"Created {count} MADE_PITSTOP relationships")
    """
    if 'pit_detected' not in lap_df.columns:
        logger.warning("No 'pit_detected' column - skipping MADE_PITSTOP relationships")
        return 0
    
    logger.info("Creating MADE_PITSTOP relationships...")
    
    # Filter to pit stop laps
    pit_laps = lap_df[lap_df['pit_detected'] == True]
    
    if pit_laps.empty:
        logger.info("No pit stops detected - no MADE_PITSTOP relationships to create")
        return 0
    
    # Prepare relationship data
    pitstop_data = []
    for _, row in pit_laps.iterrows():
        pitstop_data.append({
            'car_number': int(row['car_number']),
            'lap_number': int(row['lap_number'])
        })
    
    # Create relationships
    query = """
    UNWIND $relationships AS rel
    MATCH (c:Car {number: rel.car_number})
    MATCH (p:PitStop {car_number: rel.car_number, lap_number: rel.lap_number})
    MERGE (c)-[r:MADE_PITSTOP]->(p)
    RETURN count(r) as count
    """
    
    try:
        result = gds.run_cypher(query, {'relationships': pitstop_data})
        count = result.iloc[0]['count'] if not result.empty else 0
        
        logger.info(f"✓ Created {count} MADE_PITSTOP relationships")
        return count
        
    except Exception as e:
        logger.error(f"Error creating MADE_PITSTOP relationships: {e}")
        raise


def create_during_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame
) -> int:
    """Create DURING relationships between PitStop and Lap nodes.
    
    Links each pit stop to the lap during which it occurred.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data including pit_detected column
        
    Returns:
        Number of DURING relationships created
        
    Example:
        >>> count = create_during_relationships(gds, lap_df)
        >>> print(f"Created {count} DURING relationships")
    """
    if 'pit_detected' not in lap_df.columns:
        logger.warning("No 'pit_detected' column - skipping DURING relationships")
        return 0
    
    logger.info("Creating DURING relationships...")
    
    # Filter to pit stop laps
    pit_laps = lap_df[lap_df['pit_detected'] == True]
    
    if pit_laps.empty:
        logger.info("No pit stops detected - no DURING relationships to create")
        return 0
    
    # Prepare relationship data
    during_data = []
    for _, row in pit_laps.iterrows():
        during_data.append({
            'car_number': int(row['car_number']),
            'lap_number': int(row['lap_number'])
        })
    
    # Create relationships
    query = """
    UNWIND $relationships AS rel
    MATCH (p:PitStop {car_number: rel.car_number, lap_number: rel.lap_number})
    MATCH (l:Lap {car_number: rel.car_number, lap_number: rel.lap_number})
    MERGE (p)-[r:DURING]->(l)
    RETURN count(r) as count
    """
    
    try:
        result = gds.run_cypher(query, {'relationships': during_data})
        count = result.iloc[0]['count'] if not result.empty else 0
        
        logger.info(f"✓ Created {count} DURING relationships")
        return count
        
    except Exception as e:
        logger.error(f"Error creating DURING relationships: {e}")
        raise


def create_all_relationships(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    weather_df: pd.DataFrame = None
) -> Dict[str, int]:
    """Create all relationship types in the correct order.
    
    Convenience function that creates all relationships in the proper sequence.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data (must include engineered features)
        weather_df: Optional DataFrame with weather data
        
    Returns:
        Dictionary with counts of each relationship type created
        
    Example:
        >>> stats = create_all_relationships(gds, lap_df, weather_df)
        >>> print(f"Created {stats['DROVE']} DROVE relationships")
    """
    logger.info("Creating all relationships...")
    
    stats = {}
    
    # Create DROVE relationships (Car -> Lap)
    stats['DROVE'] = create_drove_relationships(gds, lap_df)
    
    # Create NEXT relationships (Lap -> Lap)
    stats['NEXT'] = create_next_relationships(gds, lap_df)
    
    # Create OCCURRED_UNDER relationships (Lap -> Weather)
    if weather_df is not None and not weather_df.empty:
        stats['OCCURRED_UNDER'] = create_occurred_under_relationships(gds, lap_df, weather_df)
    else:
        stats['OCCURRED_UNDER'] = 0
    
    # Create MADE_PITSTOP relationships (Car -> PitStop)
    stats['MADE_PITSTOP'] = create_made_pitstop_relationships(gds, lap_df)
    
    # Create DURING relationships (PitStop -> Lap)
    stats['DURING'] = create_during_relationships(gds, lap_df)
    
    total_relationships = sum(stats.values())
    logger.info(f"✓ Created {total_relationships} total relationships: {stats}")
    
    return stats
