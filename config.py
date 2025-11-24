"""Configuration module for PitGraph AI.

This module manages application settings using environment variables
and provides type-safe configuration access.
"""

import os
from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field
from graphsage_config import GraphSAGEConfig


class Settings(BaseSettings):
    """Application settings loaded from environment variables.
    
    All settings can be configured via .env file or environment variables.
    Environment variable names are case-insensitive.
    """
    
    # Neo4j Connection Settings
    neo4j_uri: str = Field(
        default="bolt://localhost:7687",
        description="Neo4j connection URI (bolt://, neo4j://, or neo4j+s:// for Aura)"
    )
    neo4j_user: str = Field(
        default="neo4j",
        description="Neo4j username"
    )
    neo4j_password: str = Field(
        default="password",
        description="Neo4j password (set via environment variable)"
    )
    neo4j_database: str = Field(
        default="neo4j",
        description="Neo4j database name"
    )
    
    # Model Settings
    trained_model_path: str = Field(
        default="models/baseline_model.pkl",
        description="Path to trained model file"
    )
    embedding_dimension: int = Field(
        default=64,
        description="Dimension for FastRP embeddings"
    )
    
    # API Settings
    api_host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    api_port: int = Field(
        default=8000,
        description="API server port"
    )
    
    # Logging Settings
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)"
    )
    log_file: Optional[str] = Field(
        default="logs/pitgraph.log",
        description="Log file path (None for console only)"
    )
    
    # GraphSAGE Settings
    graphsage_model_path: str = Field(
        default="models/graphsage_model.pkl",
        description="Path to trained GraphSAGE model file"
    )
    graphsage_aggregator: str = Field(
        default="mean",
        description="GraphSAGE aggregator type (mean, pool, maxpool)"
    )
    graphsage_activation: str = Field(
        default="relu",
        description="GraphSAGE activation function (relu, sigmoid)"
    )
    graphsage_embedding_dim: int = Field(
        default=64,
        description="GraphSAGE embedding dimension (16-256)"
    )
    graphsage_sample_sizes: str = Field(
        default="25,10",
        description="GraphSAGE sample sizes as comma-separated values (e.g., '25,10' for 2-hop)"
    )
    graphsage_epochs: int = Field(
        default=10,
        description="GraphSAGE training epochs (1-100)"
    )
    graphsage_learning_rate: float = Field(
        default=0.01,
        description="GraphSAGE learning rate (0.0001-0.1)"
    )
    graphsage_batch_size: int = Field(
        default=128,
        description="GraphSAGE batch size (32-1024)"
    )
    graphsage_tolerance: float = Field(
        default=0.001,
        description="GraphSAGE early stopping tolerance (0.0001-0.01)"
    )
    graphsage_random_seed: int = Field(
        default=42,
        description="GraphSAGE random seed for reproducibility"
    )
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"
        protected_namespaces = ('settings_',)
    
    def get_graphsage_config(self) -> GraphSAGEConfig:
        """Get GraphSAGE configuration from settings.
        
        Returns:
            GraphSAGEConfig instance with values from settings
        """
        # Parse sample sizes from comma-separated string
        sample_sizes = [int(x.strip()) for x in self.graphsage_sample_sizes.split(",")]
        
        return GraphSAGEConfig(
            aggregator=self.graphsage_aggregator,
            activation_function=self.graphsage_activation,
            embedding_dimension=self.graphsage_embedding_dim,
            sample_sizes=sample_sizes,
            epochs=self.graphsage_epochs,
            learning_rate=self.graphsage_learning_rate,
            batch_size=self.graphsage_batch_size,
            tolerance=self.graphsage_tolerance,
            random_seed=self.graphsage_random_seed
        )


# Global settings instance
settings = Settings()


def validate_neo4j_uri(uri: str) -> bool:
    """Validate Neo4j URI format.
    
    Args:
        uri: Neo4j connection URI
        
    Returns:
        True if URI format is valid
        
    Raises:
        ValueError: If URI format is invalid
    """
    valid_schemes = ["bolt://", "neo4j://", "neo4j+s://", "neo4j+ssc://"]
    
    if not any(uri.startswith(scheme) for scheme in valid_schemes):
        raise ValueError(
            f"Invalid Neo4j URI scheme. Must start with one of: {valid_schemes}"
        )
    
    return True


def get_settings() -> Settings:
    """Get application settings instance.
    
    Returns:
        Settings instance with loaded configuration
    """
    return settings
