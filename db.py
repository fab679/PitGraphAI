"""Database connection module for Neo4j GDS client.

This module provides context managers and utilities for managing
Neo4j Graph Data Science client connections with proper lifecycle management.
"""

import logging
from contextlib import contextmanager
from typing import Generator, Optional

from graphdatascience import GraphDataScience

from config import settings, validate_neo4j_uri
from exceptions import DatabaseError


logger = logging.getLogger(__name__)


@contextmanager
def get_gds_client(
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None
) -> Generator[GraphDataScience, None, None]:
    """Context manager for Neo4j GDS client connections.
    
    Provides automatic connection cleanup and error handling.
    Connection parameters default to values from settings if not provided.
    
    Args:
        uri: Neo4j connection URI (defaults to settings.neo4j_uri)
        user: Neo4j username (defaults to settings.neo4j_user)
        password: Neo4j password (defaults to settings.neo4j_password)
        database: Neo4j database name (defaults to settings.neo4j_database)
        
    Yields:
        GraphDataScience client instance
        
    Raises:
        DatabaseError: If connection fails or is invalid
        
    Example:
        >>> with get_gds_client() as gds:
        ...     result = gds.run_cypher("RETURN 1 as num")
        ...     print(result)
    """
    # Use settings defaults if not provided
    uri = uri or settings.neo4j_uri
    user = user or settings.neo4j_user
    password = password or settings.neo4j_password
    database = database or settings.neo4j_database
    
    # Validate URI format
    try:
        validate_neo4j_uri(uri)
    except ValueError as e:
        logger.error(f"Invalid Neo4j URI: {e}")
        raise DatabaseError(f"Invalid Neo4j URI: {e}") from e
    
    # Create GDS client
    gds = None
    try:
        logger.info(f"Connecting to Neo4j at {uri} (database: {database})")
        gds = GraphDataScience(
            uri,
            auth=(user, password),
            database=database
        )
        
        # Verify connection with a simple query
        logger.debug("Verifying Neo4j connection...")
        gds.run_cypher("RETURN 1 as test")
        logger.info("Successfully connected to Neo4j")
        
        yield gds
        
    except Exception as e:
        logger.error(f"Failed to connect to Neo4j: {e}", exc_info=True)
        raise DatabaseError(f"Failed to connect to Neo4j: {e}") from e
        
    finally:
        if gds is not None:
            try:
                logger.debug("Closing Neo4j GDS client connection")
                gds.close()
                logger.info("Neo4j connection closed")
            except Exception as e:
                logger.warning(f"Error closing Neo4j connection: {e}")


def verify_gds_plugin() -> bool:
    """Verify that Neo4j GDS plugin is installed and accessible.
    
    Returns:
        True if GDS plugin is available
        
    Raises:
        DatabaseError: If GDS plugin is not available
    """
    try:
        with get_gds_client() as gds:
            # Try to list GDS procedures
            result = gds.run_cypher(
                "CALL gds.list() YIELD name RETURN count(name) as count"
            )
            count = result.iloc[0]["count"]
            logger.info(f"GDS plugin verified: {count} procedures available")
            return True
            
    except Exception as e:
        logger.error(f"GDS plugin verification failed: {e}")
        raise DatabaseError(
            "Neo4j GDS plugin is not available. "
            "Please ensure GDS plugin is installed in your Neo4j instance."
        ) from e


def test_connection() -> dict:
    """Test Neo4j connection and return database information.
    
    Returns:
        Dictionary with connection status and database info
        
    Example:
        >>> info = test_connection()
        >>> print(f"Connected to Neo4j {info['version']}")
    """
    try:
        with get_gds_client() as gds:
            # Get Neo4j version
            version_result = gds.run_cypher(
                "CALL dbms.components() YIELD name, versions "
                "RETURN name, versions[0] as version"
            )
            
            # Get database stats
            stats_result = gds.run_cypher(
                "MATCH (n) RETURN count(n) as node_count"
            )
            
            # Get GDS version
            gds_version = gds.version()
            
            info = {
                "status": "connected",
                "neo4j_version": version_result.iloc[0]["version"],
                "gds_version": gds_version,
                "database": settings.neo4j_database,
                "node_count": stats_result.iloc[0]["node_count"],
                "uri": settings.neo4j_uri
            }
            
            logger.info(f"Connection test successful: {info}")
            return info
            
    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        return {
            "status": "failed",
            "error": str(e)
        }
