"""Node creation functions for Neo4j graph.

This module provides functions to create nodes in the Neo4j graph,
including Car, Lap, Weather, and PitStop nodes with batch operations.
"""

import logging
from typing import Dict, List
import pandas as pd
from graphdatascience import GraphDataScience

logger = logging.getLogger(__name__)


def create_car_nodes(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    results_df: pd.DataFrame = None
) -> int:
    """Create Car nodes with UNWIND batch operation.
    
    Creates one Car node for each unique car in the race data.
    Enriches with information from results if available.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data (must have 'car_number' column)
        results_df: Optional DataFrame with race results for additional properties
        
    Returns:
        Number of Car nodes created
        
    Example:
        >>> count = create_car_nodes(gds, lap_df, results_df)
        >>> print(f"Created {count} Car nodes")
    """
    logger.info("Creating Car nodes...")
    
    # Get unique cars from lap data
    unique_cars = lap_df[['car_number', 'vehicle_id']].drop_duplicates()
    
    # Prepare car data
    car_data = []
    for _, row in unique_cars.iterrows():
        car_number = int(row['car_number'])
        vehicle_id = row['vehicle_id']
        
        car_props = {
            'number': car_number,
            'vehicle_id': vehicle_id,
            'class': 'GR Cup'  # Default for GR Cup series
        }
        
        # Enrich with results data if available
        if results_df is not None and not results_df.empty:
            car_result = results_df[results_df['car_number'] == car_number]
            if not car_result.empty:
                result_row = car_result.iloc[0]
                
                if 'class_type' in result_row:
                    car_props['class'] = result_row['class_type']
                
                if 'vehicle' in result_row:
                    car_props['vehicle'] = result_row['vehicle']
                
                if 'total_laps' in result_row:
                    car_props['total_laps'] = int(result_row['total_laps'])
                
                if 'position' in result_row:
                    car_props['final_position'] = int(result_row['position'])
        
        car_data.append(car_props)
    
    # Create nodes using UNWIND batch operation
    query = """
    UNWIND $cars AS car
    MERGE (c:Car {number: car.number})
    SET c.vehicle_id = car.vehicle_id,
        c.class = car.class,
        c.vehicle = coalesce(car.vehicle, c.vehicle),
        c.total_laps = coalesce(car.total_laps, c.total_laps),
        c.final_position = coalesce(car.final_position, c.final_position)
    RETURN count(c) as count
    """
    
    try:
        result = gds.run_cypher(query, {'cars': car_data})
        count = result.iloc[0]['count'] if not result.empty else 0
        
        logger.info(f"✓ Created {count} Car nodes")
        return count
        
    except Exception as e:
        logger.error(f"Error creating Car nodes: {e}")
        raise


def create_lap_nodes(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    batch_size: int = 1000
) -> int:
    """Create Lap nodes with properties in batches.
    
    Creates Lap nodes with all engineered features. Uses batch processing
    for better performance with large datasets.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data and engineered features
        batch_size: Number of nodes to create per batch (default: 1000)
        
    Returns:
        Number of Lap nodes created
        
    Example:
        >>> count = create_lap_nodes(gds, enriched_lap_df)
        >>> print(f"Created {count} Lap nodes")
    """
    logger.info(f"Creating Lap nodes (batch_size={batch_size})...")
    
    # Prepare lap data
    lap_data = []
    for _, row in lap_df.iterrows():
        lap_props = {
            'car_number': int(row['car_number']),
            'lap_number': int(row['lap_number']),
            'lap_seconds': float(row['lap_seconds']),
            'vehicle_id': row['vehicle_id']
        }
        
        # Add optional properties if they exist
        optional_fields = [
            'lap_delta', 'tire_age', 'position', 'pit_detected',
            'pit_threshold', 'post_pit_gain', 'lap_seconds_ma3',
            'lap_seconds_std3', 'cumulative_time'
        ]
        
        for field in optional_fields:
            if field in row and pd.notna(row[field]):
                # Convert numpy types to Python types
                value = row[field]
                if isinstance(value, (pd.Int64Dtype, pd.Int32Dtype)):
                    lap_props[field] = int(value)
                elif isinstance(value, bool):
                    lap_props[field] = bool(value)
                else:
                    lap_props[field] = float(value)
        
        lap_data.append(lap_props)
    
    # Create nodes in batches
    query = """
    UNWIND $laps AS lap
    MERGE (l:Lap {car_number: lap.car_number, lap_number: lap.lap_number})
    SET l.lap_seconds = lap.lap_seconds,
        l.vehicle_id = lap.vehicle_id,
        l.lap_delta = lap.lap_delta,
        l.tire_age = lap.tire_age,
        l.position = lap.position,
        l.pit_detected = lap.pit_detected,
        l.pit_threshold = lap.pit_threshold,
        l.post_pit_gain = lap.post_pit_gain,
        l.lap_seconds_ma3 = lap.lap_seconds_ma3,
        l.lap_seconds_std3 = lap.lap_seconds_std3,
        l.cumulative_time = lap.cumulative_time
    RETURN count(l) as count
    """
    
    total_created = 0
    
    try:
        # Process in batches
        for i in range(0, len(lap_data), batch_size):
            batch = lap_data[i:i + batch_size]
            
            result = gds.run_cypher(query, {'laps': batch})
            count = result.iloc[0]['count'] if not result.empty else 0
            total_created += count
            
            if (i // batch_size + 1) % 10 == 0:
                logger.debug(f"Processed {i + len(batch)}/{len(lap_data)} laps")
        
        logger.info(f"✓ Created {total_created} Lap nodes")
        return total_created
        
    except Exception as e:
        logger.error(f"Error creating Lap nodes: {e}")
        raise


def create_weather_nodes(
    gds: GraphDataScience,
    weather_df: pd.DataFrame
) -> int:
    """Create Weather nodes from weather data.
    
    Creates Weather nodes with temperature, humidity, and other conditions.
    
    Args:
        gds: GraphDataScience client instance
        weather_df: DataFrame with weather data
        
    Returns:
        Number of Weather nodes created
        
    Example:
        >>> count = create_weather_nodes(gds, weather_df)
        >>> print(f"Created {count} Weather nodes")
    """
    if weather_df.empty:
        logger.info("No weather data to create nodes from")
        return 0
    
    logger.info("Creating Weather nodes...")
    
    # Prepare weather data
    weather_data = []
    for _, row in weather_df.iterrows():
        weather_props = {}
        
        # Required fields
        if 'timestamp' in row:
            # Convert timestamp to string for Neo4j
            weather_props['timestamp'] = str(row['timestamp'])
        
        # Optional fields
        optional_fields = [
            'air_temp', 'track_temp', 'humidity', 'pressure',
            'wind_speed', 'wind_direction', 'rain'
        ]
        
        for field in optional_fields:
            if field in row and pd.notna(row[field]):
                weather_props[field] = float(row[field])
        
        if weather_props:  # Only add if we have data
            weather_data.append(weather_props)
    
    if not weather_data:
        logger.info("No valid weather data to create nodes from")
        return 0
    
    # Create nodes using UNWIND
    query = """
    UNWIND $weather AS w
    MERGE (wn:Weather {timestamp: w.timestamp})
    SET wn.air_temp = w.air_temp,
        wn.track_temp = w.track_temp,
        wn.humidity = w.humidity,
        wn.pressure = w.pressure,
        wn.wind_speed = w.wind_speed,
        wn.wind_direction = w.wind_direction,
        wn.rain = w.rain
    RETURN count(wn) as count
    """
    
    try:
        result = gds.run_cypher(query, {'weather': weather_data})
        count = result.iloc[0]['count'] if not result.empty else 0
        
        logger.info(f"✓ Created {count} Weather nodes")
        return count
        
    except Exception as e:
        logger.error(f"Error creating Weather nodes: {e}")
        raise


def create_pitstop_nodes(
    gds: GraphDataScience,
    lap_df: pd.DataFrame
) -> int:
    """Create PitStop nodes from detected pit stops.
    
    Creates PitStop nodes for laps where pit stops were detected.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data including 'pit_detected' column
        
    Returns:
        Number of PitStop nodes created
        
    Example:
        >>> count = create_pitstop_nodes(gds, lap_df)
        >>> print(f"Created {count} PitStop nodes")
    """
    if 'pit_detected' not in lap_df.columns:
        logger.warning("No 'pit_detected' column found - skipping PitStop node creation")
        return 0
    
    logger.info("Creating PitStop nodes...")
    
    # Filter to pit stop laps
    pit_laps = lap_df[lap_df['pit_detected'] == True].copy()
    
    if pit_laps.empty:
        logger.info("No pit stops detected - no PitStop nodes to create")
        return 0
    
    # Prepare pit stop data
    pitstop_data = []
    for _, row in pit_laps.iterrows():
        pit_props = {
            'car_number': int(row['car_number']),
            'lap_number': int(row['lap_number']),
            'duration': float(row['lap_seconds']),  # Pit lap time as duration
            'tire_change': True  # Assume tire change for GR Cup
        }
        
        # Add optional properties
        if 'post_pit_gain' in row and pd.notna(row['post_pit_gain']):
            pit_props['post_pit_gain'] = float(row['post_pit_gain'])
        
        if 'pit_threshold' in row and pd.notna(row['pit_threshold']):
            pit_props['threshold'] = float(row['pit_threshold'])
        
        pitstop_data.append(pit_props)
    
    # Create nodes using UNWIND
    query = """
    UNWIND $pitstops AS pit
    MERGE (p:PitStop {car_number: pit.car_number, lap_number: pit.lap_number})
    SET p.duration = pit.duration,
        p.tire_change = pit.tire_change,
        p.post_pit_gain = pit.post_pit_gain,
        p.threshold = pit.threshold
    RETURN count(p) as count
    """
    
    try:
        result = gds.run_cypher(query, {'pitstops': pitstop_data})
        count = result.iloc[0]['count'] if not result.empty else 0
        
        logger.info(f"✓ Created {count} PitStop nodes")
        return count
        
    except Exception as e:
        logger.error(f"Error creating PitStop nodes: {e}")
        raise


def create_all_nodes(
    gds: GraphDataScience,
    lap_df: pd.DataFrame,
    weather_df: pd.DataFrame = None,
    results_df: pd.DataFrame = None
) -> Dict[str, int]:
    """Create all node types in the correct order.
    
    Convenience function that creates all nodes in the proper sequence.
    
    Args:
        gds: GraphDataScience client instance
        lap_df: DataFrame with lap data (must include engineered features)
        weather_df: Optional DataFrame with weather data
        results_df: Optional DataFrame with race results
        
    Returns:
        Dictionary with counts of each node type created
        
    Example:
        >>> stats = create_all_nodes(gds, lap_df, weather_df, results_df)
        >>> print(f"Created {stats['Car']} cars, {stats['Lap']} laps")
    """
    logger.info("Creating all nodes...")
    
    stats = {}
    
    # Create Car nodes
    stats['Car'] = create_car_nodes(gds, lap_df, results_df)
    
    # Create Lap nodes
    stats['Lap'] = create_lap_nodes(gds, lap_df)
    
    # Create Weather nodes (if data available)
    if weather_df is not None and not weather_df.empty:
        stats['Weather'] = create_weather_nodes(gds, weather_df)
    else:
        stats['Weather'] = 0
    
    # Create PitStop nodes
    stats['PitStop'] = create_pitstop_nodes(gds, lap_df)
    
    total_nodes = sum(stats.values())
    logger.info(f"✓ Created {total_nodes} total nodes: {stats}")
    
    return stats
