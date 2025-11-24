"""Custom exception classes for PitGraph AI.

This module defines a hierarchy of custom exceptions for different
error scenarios in the PitGraph AI system. All exceptions inherit
from the base PitGraphError class.
"""


class PitGraphError(Exception):
    """Base exception for all PitGraph AI errors.
    
    All custom exceptions in the PitGraph AI system should inherit
    from this base class to allow for unified error handling.
    
    Attributes:
        message: Human-readable error message
        details: Optional dictionary with additional error context
    """
    
    def __init__(self, message: str, details: dict = None):
        """Initialize PitGraphError.
        
        Args:
            message: Error message
            details: Optional dictionary with additional context
        """
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        """Return string representation of error."""
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message


class ConfigurationError(PitGraphError):
    """Exception raised for configuration and environment variable issues.
    
    This exception is raised when:
    - Required environment variables are missing
    - Configuration values are invalid
    - .env file cannot be loaded
    - Settings validation fails
    
    Example:
        >>> if not os.getenv("NEO4J_URI"):
        ...     raise ConfigurationError(
        ...         "NEO4J_URI environment variable is required",
        ...         details={"variable": "NEO4J_URI"}
        ...     )
    """
    pass


class DatabaseError(PitGraphError):
    """Exception raised for Neo4j connection and query issues.
    
    This exception is raised when:
    - Neo4j connection fails
    - Authentication fails
    - Cypher query execution fails
    - GDS plugin is not available
    - Graph projection operations fail
    - Transaction errors occur
    
    Example:
        >>> try:
        ...     gds.run_cypher("INVALID QUERY")
        ... except Exception as e:
        ...     raise DatabaseError(
        ...         "Cypher query failed",
        ...         details={"query": "INVALID QUERY", "error": str(e)}
        ...     )
    """
    pass


class DataValidationError(PitGraphError):
    """Exception raised for data validation failures.
    
    This exception is raised when:
    - CSV files are missing or malformed
    - Required columns are missing
    - Data types are incorrect
    - Data values are out of valid range
    - Data integrity constraints are violated
    - Duplicate records are detected
    
    Example:
        >>> if df["lap_seconds"].isna().any():
        ...     raise DataValidationError(
        ...         "Lap times contain null values",
        ...         details={"column": "lap_seconds", "null_count": df["lap_seconds"].isna().sum()}
        ...     )
    """
    pass


class ModelError(PitGraphError):
    """Exception raised for model training and prediction issues.
    
    This exception is raised when:
    - Model training fails
    - Model file cannot be loaded
    - Model prediction fails
    - Feature extraction fails
    - Model evaluation fails
    - Model serialization/deserialization fails
    
    Example:
        >>> if not model_path.exists():
        ...     raise ModelError(
        ...         "Model file not found",
        ...         details={"path": str(model_path)}
        ...     )
    """
    pass


class ETLError(PitGraphError):
    """Exception raised for ETL pipeline errors.
    
    This exception is raised when:
    - Data loading fails
    - Data transformation fails
    - Node/relationship creation fails
    - Feature engineering fails
    - ETL pipeline execution fails
    
    Example:
        >>> try:
        ...     load_race_data(data_dir)
        ... except Exception as e:
        ...     raise ETLError(
        ...         "Failed to load race data",
        ...         details={"data_dir": data_dir, "error": str(e)}
        ...     )
    """
    pass


class GDSError(PitGraphError):
    """Exception raised for Graph Data Science algorithm errors.
    
    This exception is raised when:
    - Graph projection creation fails
    - GDS algorithm execution fails
    - Embedding computation fails
    - Community detection fails
    - Centrality computation fails
    
    Example:
        >>> try:
        ...     gds.fastRP.write(graph_name, embeddingDimension=64)
        ... except Exception as e:
        ...     raise GDSError(
        ...         "FastRP embedding computation failed",
        ...         details={"graph": graph_name, "error": str(e)}
        ...     )
    """
    pass


class VisualizationError(PitGraphError):
    """Exception raised for visualization errors.
    
    This exception is raised when:
    - Graph visualization creation fails
    - Rendering fails
    - Export to HTML fails
    - neo4j-viz operations fail
    
    Example:
        >>> try:
        ...     VG.render(width="100%", height="800px")
        ... except Exception as e:
        ...     raise VisualizationError(
        ...         "Graph rendering failed",
        ...         details={"error": str(e)}
        ...     )
    """
    pass


class APIError(PitGraphError):
    """Exception raised for API service errors.
    
    This exception is raised when:
    - API request validation fails
    - API response generation fails
    - API timeout occurs
    - API authentication fails
    
    Example:
        >>> if not car_number:
        ...     raise APIError(
        ...         "Car number is required",
        ...         details={"parameter": "car_number"}
        ...     )
    """
    pass


# Convenience function for error context
def add_error_context(exception: Exception, **context) -> PitGraphError:
    """Add context to an existing exception and convert to PitGraphError.
    
    This function wraps a standard exception in a PitGraphError subclass
    and adds additional context information.
    
    Args:
        exception: Original exception
        **context: Additional context key-value pairs
        
    Returns:
        PitGraphError with added context
        
    Example:
        >>> try:
        ...     result = risky_operation()
        ... except ValueError as e:
        ...     raise add_error_context(e, operation="risky_operation", input=data)
    """
    error_type = type(exception).__name__
    message = f"{error_type}: {str(exception)}"
    
    # Determine appropriate PitGraphError subclass
    if "database" in message.lower() or "neo4j" in message.lower():
        return DatabaseError(message, details=context)
    elif "model" in message.lower():
        return ModelError(message, details=context)
    elif "data" in message.lower() or "validation" in message.lower():
        return DataValidationError(message, details=context)
    elif "config" in message.lower() or "environment" in message.lower():
        return ConfigurationError(message, details=context)
    else:
        return PitGraphError(message, details=context)
