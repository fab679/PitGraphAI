"""GraphSAGE configuration management for PitGraph AI.

This module provides configuration management for GraphSAGE model training,
including hyperparameter validation, environment variable loading, and
serialization support.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any
import os
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class GraphSAGEConfig:
    """GraphSAGE training configuration.
    
    This dataclass encapsulates all hyperparameters needed for training
    a GraphSAGE model using Neo4j GDS. All parameters have sensible defaults
    and can be loaded from environment variables.
    
    Attributes:
        aggregator: How to combine neighbor features (mean, pool, maxpool)
        activation_function: Activation function for neural network (relu, sigmoid)
        embedding_dimension: Output embedding size (16-256)
        sample_sizes: Multi-hop sampling strategy (e.g., [25, 10] for 2-hop)
        epochs: Number of training epochs (1-100)
        learning_rate: Adam optimizer learning rate (0.0001-0.1)
        batch_size: Mini-batch size for training (32-1024)
        tolerance: Early stopping tolerance (0.0001-0.01)
        random_seed: Random seed for reproducibility
        
    Example:
        >>> config = GraphSAGEConfig()
        >>> config.validate()
        True
        >>> config = GraphSAGEConfig.from_env()
        >>> print(config.embedding_dimension)
        64
    """
    
    # Model architecture
    aggregator: str = "mean"
    activation_function: str = "relu"
    embedding_dimension: int = 64
    sample_sizes: List[int] = field(default_factory=lambda: [25, 10])
    
    # Training parameters
    epochs: int = 10
    learning_rate: float = 0.01
    batch_size: int = 128
    tolerance: float = 0.001
    random_seed: int = 42
    
    @classmethod
    def from_env(cls) -> "GraphSAGEConfig":
        """Load configuration from environment variables.
        
        Reads GraphSAGE configuration from environment variables with the
        prefix GRAPHSAGE_. Falls back to defaults if variables are not set.
        
        Environment Variables:
            GRAPHSAGE_AGGREGATOR: Aggregation method (default: mean)
            GRAPHSAGE_ACTIVATION: Activation function (default: relu)
            GRAPHSAGE_EMBEDDING_DIM: Embedding dimension (default: 64)
            GRAPHSAGE_SAMPLE_SIZES: Comma-separated sample sizes (default: 25,10)
            GRAPHSAGE_EPOCHS: Number of epochs (default: 10)
            GRAPHSAGE_LEARNING_RATE: Learning rate (default: 0.01)
            GRAPHSAGE_BATCH_SIZE: Batch size (default: 128)
            GRAPHSAGE_TOLERANCE: Early stopping tolerance (default: 0.001)
            GRAPHSAGE_RANDOM_SEED: Random seed (default: 42)
            
        Returns:
            GraphSAGEConfig instance with values from environment
            
        Example:
            >>> os.environ["GRAPHSAGE_EMBEDDING_DIM"] = "128"
            >>> config = GraphSAGEConfig.from_env()
            >>> print(config.embedding_dimension)
            128
        """
        try:
            # Parse sample sizes from comma-separated string
            sample_sizes_str = os.getenv("GRAPHSAGE_SAMPLE_SIZES", "25,10")
            sample_sizes = [int(x.strip()) for x in sample_sizes_str.split(",")]
            
            config = cls(
                aggregator=os.getenv("GRAPHSAGE_AGGREGATOR", "mean"),
                activation_function=os.getenv("GRAPHSAGE_ACTIVATION", "relu"),
                embedding_dimension=int(os.getenv("GRAPHSAGE_EMBEDDING_DIM", "64")),
                sample_sizes=sample_sizes,
                epochs=int(os.getenv("GRAPHSAGE_EPOCHS", "10")),
                learning_rate=float(os.getenv("GRAPHSAGE_LEARNING_RATE", "0.01")),
                batch_size=int(os.getenv("GRAPHSAGE_BATCH_SIZE", "128")),
                tolerance=float(os.getenv("GRAPHSAGE_TOLERANCE", "0.001")),
                random_seed=int(os.getenv("GRAPHSAGE_RANDOM_SEED", "42"))
            )
            
            logger.info(f"Loaded GraphSAGE config from environment: {config}")
            return config
            
        except (ValueError, TypeError) as e:
            logger.warning(f"Error parsing environment variables: {e}. Using defaults.")
            return cls()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "GraphSAGEConfig":
        """Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
            
        Returns:
            GraphSAGEConfig instance
            
        Example:
            >>> config_dict = {"embedding_dimension": 128, "epochs": 20}
            >>> config = GraphSAGEConfig.from_dict(config_dict)
            >>> print(config.embedding_dimension)
            128
        """
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.
        
        Returns:
            Dictionary representation of configuration
            
        Example:
            >>> config = GraphSAGEConfig()
            >>> config_dict = config.to_dict()
            >>> print(config_dict["embedding_dimension"])
            64
        """
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert configuration to JSON string.
        
        Returns:
            JSON string representation
            
        Example:
            >>> config = GraphSAGEConfig()
            >>> json_str = config.to_json()
            >>> print(json_str)
            {"aggregator": "mean", ...}
        """
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "GraphSAGEConfig":
        """Create configuration from JSON string.
        
        Args:
            json_str: JSON string with configuration
            
        Returns:
            GraphSAGEConfig instance
            
        Example:
            >>> json_str = '{"embedding_dimension": 128}'
            >>> config = GraphSAGEConfig.from_json(json_str)
            >>> print(config.embedding_dimension)
            128
        """
        config_dict = json.loads(json_str)
        return cls.from_dict(config_dict)
    
    def validate(self) -> bool:
        """Validate configuration parameters.
        
        Checks that all hyperparameters are within valid ranges and
        have appropriate types. Raises AssertionError if validation fails.
        
        Returns:
            True if validation passes
            
        Raises:
            AssertionError: If any parameter is invalid
            
        Example:
            >>> config = GraphSAGEConfig()
            >>> config.validate()
            True
            >>> config.aggregator = "invalid"
            >>> config.validate()
            AssertionError: Invalid aggregator: invalid. Must be one of: mean, pool, maxpool
        """
        # Validate aggregator
        valid_aggregators = ["mean", "pool", "maxpool"]
        assert self.aggregator in valid_aggregators, (
            f"Invalid aggregator: {self.aggregator}. "
            f"Must be one of: {', '.join(valid_aggregators)}"
        )
        
        # Validate activation function
        valid_activations = ["relu", "sigmoid"]
        assert self.activation_function in valid_activations, (
            f"Invalid activation function: {self.activation_function}. "
            f"Must be one of: {', '.join(valid_activations)}"
        )
        
        # Validate embedding dimension
        assert 16 <= self.embedding_dimension <= 256, (
            f"Embedding dimension must be between 16 and 256, got {self.embedding_dimension}"
        )
        
        # Validate sample sizes
        assert len(self.sample_sizes) > 0, "Sample sizes list cannot be empty"
        assert all(s > 0 for s in self.sample_sizes), (
            f"All sample sizes must be positive, got {self.sample_sizes}"
        )
        assert all(s <= 100 for s in self.sample_sizes), (
            f"Sample sizes should not exceed 100 for performance, got {self.sample_sizes}"
        )
        
        # Validate epochs
        assert 1 <= self.epochs <= 100, (
            f"Epochs must be between 1 and 100, got {self.epochs}"
        )
        
        # Validate learning rate
        assert 0.0001 <= self.learning_rate <= 0.1, (
            f"Learning rate must be between 0.0001 and 0.1, got {self.learning_rate}"
        )
        
        # Validate batch size
        assert 32 <= self.batch_size <= 1024, (
            f"Batch size must be between 32 and 1024, got {self.batch_size}"
        )
        
        # Validate tolerance
        assert 0.0001 <= self.tolerance <= 0.01, (
            f"Tolerance must be between 0.0001 and 0.01, got {self.tolerance}"
        )
        
        # Validate random seed
        assert isinstance(self.random_seed, int), (
            f"Random seed must be an integer, got {type(self.random_seed)}"
        )
        
        logger.debug(f"Configuration validation passed: {self}")
        return True
    
    def __str__(self) -> str:
        """String representation of configuration.
        
        Returns:
            Human-readable string representation
        """
        return (
            f"GraphSAGEConfig("
            f"aggregator={self.aggregator}, "
            f"activation={self.activation_function}, "
            f"embedding_dim={self.embedding_dimension}, "
            f"sample_sizes={self.sample_sizes}, "
            f"epochs={self.epochs}, "
            f"lr={self.learning_rate}, "
            f"batch_size={self.batch_size})"
        )
    
    def __repr__(self) -> str:
        """Detailed representation of configuration.
        
        Returns:
            Detailed string representation
        """
        return (
            f"GraphSAGEConfig(\n"
            f"  aggregator='{self.aggregator}',\n"
            f"  activation_function='{self.activation_function}',\n"
            f"  embedding_dimension={self.embedding_dimension},\n"
            f"  sample_sizes={self.sample_sizes},\n"
            f"  epochs={self.epochs},\n"
            f"  learning_rate={self.learning_rate},\n"
            f"  batch_size={self.batch_size},\n"
            f"  tolerance={self.tolerance},\n"
            f"  random_seed={self.random_seed}\n"
            f")"
        )


# Convenience function for quick config creation
def get_default_config() -> GraphSAGEConfig:
    """Get default GraphSAGE configuration.
    
    Returns:
        GraphSAGEConfig with default values
        
    Example:
        >>> config = get_default_config()
        >>> print(config.embedding_dimension)
        64
    """
    return GraphSAGEConfig()


def get_config_from_env() -> GraphSAGEConfig:
    """Get GraphSAGE configuration from environment variables.
    
    Returns:
        GraphSAGEConfig loaded from environment
        
    Example:
        >>> config = get_config_from_env()
        >>> config.validate()
        True
    """
    return GraphSAGEConfig.from_env()


if __name__ == "__main__":
    # Example usage and testing
    import sys
    
    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    print("=" * 60)
    print("GraphSAGE Configuration Module")
    print("=" * 60)
    
    # Test default configuration
    print("\n1. Default Configuration:")
    config = GraphSAGEConfig()
    print(config)
    print(f"Validation: {config.validate()}")
    
    # Test loading from environment
    print("\n2. Configuration from Environment:")
    env_config = GraphSAGEConfig.from_env()
    print(env_config)
    print(f"Validation: {env_config.validate()}")
    
    # Test serialization
    print("\n3. Serialization:")
    config_dict = config.to_dict()
    print(f"Dictionary: {config_dict}")
    
    json_str = config.to_json()
    print(f"JSON: {json_str}")
    
    # Test deserialization
    print("\n4. Deserialization:")
    config_from_dict = GraphSAGEConfig.from_dict(config_dict)
    print(f"From dict: {config_from_dict}")
    
    config_from_json = GraphSAGEConfig.from_json(json_str)
    print(f"From JSON: {config_from_json}")
    
    # Test validation with invalid values
    print("\n5. Validation Tests:")
    try:
        invalid_config = GraphSAGEConfig(aggregator="invalid")
        invalid_config.validate()
    except AssertionError as e:
        print(f"✓ Caught invalid aggregator: {e}")
    
    try:
        invalid_config = GraphSAGEConfig(embedding_dimension=500)
        invalid_config.validate()
    except AssertionError as e:
        print(f"✓ Caught invalid embedding dimension: {e}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
