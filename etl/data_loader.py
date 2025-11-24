"""Data loading functions for CSV files.

This module provides functions to load race data from CSV files,
validate data structure and content, and handle errors gracefully.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from exceptions import DataValidationError

logger = logging.getLogger(__name__)


def load_race_data(data_dir: str) -> Dict[str, pd.DataFrame]:
    """Load all race data CSV files from the specified directory.
    
    This function loads lap times, telemetry, weather, and results data
    from CSV files in the race data directory. It handles different CSV
    formats and delimiters automatically.
    
    Args:
        data_dir: Path to directory containing race CSV files
        
    Returns:
        Dictionary mapping data type to DataFrame:
            - 'lap_times': Lap timing data
            - 'lap_start': Lap start timestamps
            - 'lap_end': Lap end timestamps
            - 'telemetry': Telemetry data (speed, throttle, etc.)
            - 'weather': Weather conditions
            - 'results': Race results and standings
            
    Raises:
        FileNotFoundError: If data directory doesn't exist
        DataValidationError: If required files are missing
        
    Example:
        >>> data = load_race_data("data/VIR/Race 1")
        >>> print(f"Loaded {len(data['lap_times'])} lap records")
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    if not data_path.is_dir():
        raise ValueError(f"Path is not a directory: {data_dir}")
    
    logger.info(f"Loading race data from: {data_dir}")
    
    data = {}
    
    # Load lap timing data
    try:
        lap_time_file = _find_file(data_path, ["lap_time", "vir_lap_time"])
        if lap_time_file:
            logger.debug(f"Loading lap times from: {lap_time_file.name}")
            data['lap_times'] = pd.read_csv(lap_time_file)
            logger.info(f"Loaded {len(data['lap_times'])} lap time records")
        else:
            logger.warning("Lap time file not found")
    except Exception as e:
        logger.error(f"Error loading lap times: {e}")
        raise DataValidationError(f"Failed to load lap times: {e}") from e
    
    # Load lap start timestamps
    try:
        lap_start_file = _find_file(data_path, ["lap_start", "vir_lap_start"])
        if lap_start_file:
            logger.debug(f"Loading lap start times from: {lap_start_file.name}")
            data['lap_start'] = pd.read_csv(lap_start_file)
            logger.info(f"Loaded {len(data['lap_start'])} lap start records")
    except Exception as e:
        logger.warning(f"Could not load lap start times: {e}")
        data['lap_start'] = pd.DataFrame()
    
    # Load lap end timestamps
    try:
        lap_end_file = _find_file(data_path, ["lap_end", "vir_lap_end"])
        if lap_end_file:
            logger.debug(f"Loading lap end times from: {lap_end_file.name}")
            data['lap_end'] = pd.read_csv(lap_end_file)
            logger.info(f"Loaded {len(data['lap_end'])} lap end records")
    except Exception as e:
        logger.warning(f"Could not load lap end times: {e}")
        data['lap_end'] = pd.DataFrame()
    
    # Load telemetry data
    try:
        telemetry_file = _find_file(data_path, ["telemetry", "vir_telemetry"])
        if telemetry_file:
            logger.debug(f"Loading telemetry from: {telemetry_file.name}")
            data['telemetry'] = pd.read_csv(telemetry_file)
            logger.info(f"Loaded {len(data['telemetry'])} telemetry records")
    except Exception as e:
        logger.warning(f"Could not load telemetry: {e}")
        data['telemetry'] = pd.DataFrame()
    
    # Load weather data (semicolon-delimited)
    try:
        weather_file = _find_file(data_path, ["Weather", "weather"])
        if weather_file:
            logger.debug(f"Loading weather from: {weather_file.name}")
            data['weather'] = pd.read_csv(weather_file, sep=';')
            logger.info(f"Loaded {len(data['weather'])} weather records")
    except Exception as e:
        logger.warning(f"Could not load weather: {e}")
        data['weather'] = pd.DataFrame()
    
    # Load race results (semicolon-delimited)
    try:
        results_file = _find_file(data_path, ["Results by Class", "Provisional Results by Class"])
        if results_file:
            logger.debug(f"Loading results from: {results_file.name}")
            data['results'] = pd.read_csv(results_file, sep=';')
            logger.info(f"Loaded {len(data['results'])} result records")
    except Exception as e:
        logger.warning(f"Could not load results: {e}")
        data['results'] = pd.DataFrame()
    
    # Verify we have at least lap timing data
    if 'lap_times' not in data or data['lap_times'].empty:
        raise DataValidationError("No lap timing data found - this is required")
    
    logger.info(f"Successfully loaded {len(data)} data files")
    return data


def _find_file(directory: Path, patterns: List[str]) -> Optional[Path]:
    """Find a file in directory matching any of the given patterns.
    
    Args:
        directory: Directory to search
        patterns: List of filename patterns to match (case-insensitive)
        
    Returns:
        Path to first matching file, or None if not found
    """
    for file in directory.iterdir():
        if file.is_file():
            filename_lower = file.name.lower()
            for pattern in patterns:
                if pattern.lower() in filename_lower:
                    return file
    return None


def validate_data(data: Dict[str, pd.DataFrame]) -> None:
    """Validate loaded race data for required columns and data types.
    
    Checks that all required columns are present and contain valid data.
    Raises detailed errors for any validation failures.
    
    Args:
        data: Dictionary of DataFrames from load_race_data()
        
    Raises:
        DataValidationError: If validation fails
        
    Example:
        >>> data = load_race_data("data/VIR/Race 1")
        >>> validate_data(data)  # Raises if invalid
    """
    logger.info("Validating race data...")
    
    # Validate lap times (required)
    if 'lap_times' not in data or data['lap_times'].empty:
        raise DataValidationError("Lap times data is required but missing")
    
    lap_df = data['lap_times']
    
    # Check for required columns in lap times
    required_lap_columns = ['lap', 'vehicle_id', 'value']
    missing_columns = set(required_lap_columns) - set(lap_df.columns)
    if missing_columns:
        raise DataValidationError(
            f"Lap times missing required columns: {missing_columns}"
        )
    
    # Validate lap numbers
    if lap_df['lap'].isna().any():
        raise DataValidationError("Lap times contain null lap numbers")
    
    if (lap_df['lap'] < 0).any():
        raise DataValidationError("Lap times contain negative lap numbers")
    
    # Validate vehicle IDs
    if lap_df['vehicle_id'].isna().any():
        raise DataValidationError("Lap times contain null vehicle IDs")
    
    # Validate lap time values (convert to seconds if needed)
    if lap_df['value'].isna().any():
        logger.warning("Lap times contain null values - these will be filtered")
    
    # Check for reasonable lap time values (should be positive)
    valid_times = lap_df['value'].dropna()
    if len(valid_times) > 0:
        # Convert milliseconds to seconds if values are very large
        if valid_times.median() > 1000:
            logger.info("Lap times appear to be in milliseconds, will convert to seconds")
    
    logger.info(f"Lap times validation passed: {len(lap_df)} records")
    
    # Validate weather data (optional but check if present)
    if 'weather' in data and not data['weather'].empty:
        weather_df = data['weather']
        expected_weather_columns = ['AIR_TEMP', 'TRACK_TEMP', 'HUMIDITY']
        
        missing_weather = set(expected_weather_columns) - set(weather_df.columns)
        if missing_weather:
            logger.warning(f"Weather data missing columns: {missing_weather}")
        else:
            logger.info(f"Weather data validation passed: {len(weather_df)} records")
    
    # Validate results data (optional but check if present)
    if 'results' in data and not data['results'].empty:
        results_df = data['results']
        expected_results_columns = ['NUMBER', 'LAPS']
        
        missing_results = set(expected_results_columns) - set(results_df.columns)
        if missing_results:
            logger.warning(f"Results data missing columns: {missing_results}")
        else:
            logger.info(f"Results data validation passed: {len(results_df)} records")
    
    logger.info("Data validation completed successfully")


def normalize_lap_data(lap_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize lap timing data to standard format.
    
    Converts lap times to seconds, extracts car numbers from vehicle IDs,
    and ensures consistent column naming.
    
    Args:
        lap_df: Raw lap timing DataFrame
        
    Returns:
        Normalized DataFrame with columns:
            - car_number: Integer car number
            - lap_number: Integer lap number
            - lap_seconds: Float lap time in seconds
            - vehicle_id: Original vehicle identifier
            
    Example:
        >>> normalized = normalize_lap_data(raw_lap_df)
        >>> print(normalized[['car_number', 'lap_number', 'lap_seconds']].head())
    """
    logger.info("Normalizing lap data...")
    
    df = lap_df.copy()
    
    # Rename columns to standard names
    df = df.rename(columns={
        'lap': 'lap_number',
        'value': 'lap_seconds'
    })
    
    # Convert lap times to seconds if in milliseconds
    if df['lap_seconds'].median() > 1000:
        logger.info("Converting lap times from milliseconds to seconds")
        df['lap_seconds'] = df['lap_seconds'] / 1000.0
    
    # Extract car number from vehicle_id (e.g., "GR86-002-2" -> 2)
    # Try to extract the last numeric part after the last dash
    df['car_number'] = df['vehicle_id'].str.extract(r'-(\d+)$')[0]
    
    # If that doesn't work, try other patterns
    if df['car_number'].isna().all():
        # Try extracting any number from the vehicle_id
        df['car_number'] = df['vehicle_id'].str.extract(r'(\d+)')[0]
    
    # Convert to integer
    df['car_number'] = pd.to_numeric(df['car_number'], errors='coerce').astype('Int64')
    
    # Remove rows with invalid car numbers or lap times
    initial_count = len(df)
    df = df.dropna(subset=['car_number', 'lap_seconds'])
    df = df[df['lap_seconds'] > 0]  # Remove zero or negative lap times
    
    removed_count = initial_count - len(df)
    if removed_count > 0:
        logger.warning(f"Removed {removed_count} invalid lap records")
    
    # Sort by car and lap number
    df = df.sort_values(['car_number', 'lap_number']).reset_index(drop=True)
    
    logger.info(f"Normalized {len(df)} lap records for {df['car_number'].nunique()} cars")
    
    return df


def normalize_weather_data(weather_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize weather data to standard format.
    
    Args:
        weather_df: Raw weather DataFrame
        
    Returns:
        Normalized DataFrame with standard column names
    """
    if weather_df.empty:
        return weather_df
    
    logger.info("Normalizing weather data...")
    
    df = weather_df.copy()
    
    # Rename columns to standard names
    column_mapping = {
        'TIME_UTC_SECONDS': 'timestamp',
        'AIR_TEMP': 'air_temp',
        'TRACK_TEMP': 'track_temp',
        'HUMIDITY': 'humidity',
        'PRESSURE': 'pressure',
        'WIND_SPEED': 'wind_speed',
        'WIND_DIRECTION': 'wind_direction',
        'RAIN': 'rain'
    }
    
    df = df.rename(columns=column_mapping)
    
    # Convert timestamp to datetime if needed
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
    
    logger.info(f"Normalized {len(df)} weather records")
    
    return df


def normalize_results_data(results_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize race results data to standard format.
    
    Args:
        results_df: Raw results DataFrame
        
    Returns:
        Normalized DataFrame with standard column names
    """
    if results_df.empty:
        return results_df
    
    logger.info("Normalizing results data...")
    
    df = results_df.copy()
    
    # Rename columns to standard names
    column_mapping = {
        'NUMBER': 'car_number',
        'VEHICLE': 'vehicle',
        'LAPS': 'total_laps',
        'POS': 'position',
        'CLASS_TYPE': 'class_type',
        'BEST_LAP_TIME': 'best_lap_time',
        'BEST_LAP_NUM': 'best_lap_number'
    }
    
    df = df.rename(columns=column_mapping)
    
    # Convert car_number to integer
    if 'car_number' in df.columns:
        df['car_number'] = pd.to_numeric(df['car_number'], errors='coerce').astype('Int64')
    
    logger.info(f"Normalized {len(df)} result records")
    
    return df
