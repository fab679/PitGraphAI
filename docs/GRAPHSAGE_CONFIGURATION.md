# GraphSAGE Configuration Guide

## Overview

The GraphSAGE configuration module (`graphsage_config.py`) provides a type-safe, validated configuration system for GraphSAGE model training in PitGraph AI.

## Quick Start

### Using Default Configuration

```python
from graphsage_config import GraphSAGEConfig

# Create with defaults
config = GraphSAGEConfig()
print(config)
# GraphSAGEConfig(aggregator=mean, activation=relu, embedding_dim=64, ...)

# Validate configuration
config.validate()  # Returns True or raises AssertionError
```

### Loading from Environment Variables

```python
from graphsage_config import get_config_from_env

# Load from environment
config = get_config_from_env()
```

### Using with Settings Module

```python
from config import settings

# Get GraphSAGE config from application settings
config = settings.get_graphsage_config()
```

## Configuration Parameters

### Model Architecture

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `aggregator` | str | "mean" | mean, pool, maxpool | How to combine neighbor features |
| `activation_function` | str | "relu" | relu, sigmoid | Neural network activation function |
| `embedding_dimension` | int | 64 | 16-256 | Output embedding size |
| `sample_sizes` | List[int] | [25, 10] | >0, ≤100 each | Multi-hop sampling strategy |

### Training Parameters

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `epochs` | int | 10 | 1-100 | Number of training epochs |
| `learning_rate` | float | 0.01 | 0.0001-0.1 | Adam optimizer learning rate |
| `batch_size` | int | 128 | 32-1024 | Mini-batch size |
| `tolerance` | float | 0.001 | 0.0001-0.01 | Early stopping tolerance |
| `random_seed` | int | 42 | any int | Random seed for reproducibility |

## Environment Variables

Set these in your `.env` file:

```bash
# GraphSAGE Model Configuration
GRAPHSAGE_AGGREGATOR=mean
GRAPHSAGE_ACTIVATION=relu
GRAPHSAGE_EMBEDDING_DIM=64
GRAPHSAGE_SAMPLE_SIZES=25,10
GRAPHSAGE_EPOCHS=10
GRAPHSAGE_LEARNING_RATE=0.01
GRAPHSAGE_BATCH_SIZE=128
GRAPHSAGE_TOLERANCE=0.001
GRAPHSAGE_RANDOM_SEED=42
```

## Aggregator Types

### Mean (Recommended)
```python
config = GraphSAGEConfig(aggregator="mean")
```
- Averages neighbor features
- Most stable and commonly used
- Good for most use cases

### Pool
```python
config = GraphSAGEConfig(aggregator="pool")
```
- Max pooling with learned weights
- Can capture more complex patterns
- Slightly slower than mean

### MaxPool
```python
config = GraphSAGEConfig(aggregator="maxpool")
```
- Element-wise maximum
- Fastest option
- May lose information

## Sample Sizes

Sample sizes control multi-hop neighborhood sampling:

### 1-Hop Sampling (Faster)
```python
config = GraphSAGEConfig(sample_sizes=[10])
```
- Samples 10 immediate neighbors
- Faster training
- Less context

### 2-Hop Sampling (Recommended)
```python
config = GraphSAGEConfig(sample_sizes=[25, 10])
```
- Samples 25 1-hop neighbors, then 10 2-hop neighbors
- Good balance of speed and context
- Default configuration

### 3-Hop Sampling (More Context)
```python
config = GraphSAGEConfig(sample_sizes=[50, 25, 10])
```
- Samples 50→25→10 neighbors
- More context, better accuracy
- Slower training

## Serialization

### To Dictionary
```python
config = GraphSAGEConfig()
config_dict = config.to_dict()
# {'aggregator': 'mean', 'activation_function': 'relu', ...}
```

### From Dictionary
```python
config_dict = {'embedding_dimension': 128, 'epochs': 20}
config = GraphSAGEConfig.from_dict(config_dict)
```

### To JSON
```python
config = GraphSAGEConfig()
json_str = config.to_json()
# Pretty-printed JSON string
```

### From JSON
```python
json_str = '{"embedding_dimension": 128}'
config = GraphSAGEConfig.from_json(json_str)
```

## Validation

The configuration automatically validates all parameters:

```python
config = GraphSAGEConfig()

# Valid configuration
config.validate()  # Returns True

# Invalid aggregator
config.aggregator = "invalid"
config.validate()  # Raises AssertionError

# Invalid embedding dimension
config.embedding_dimension = 500
config.validate()  # Raises AssertionError
```

### Validation Rules

- **aggregator**: Must be "mean", "pool", or "maxpool"
- **activation_function**: Must be "relu" or "sigmoid"
- **embedding_dimension**: Must be between 16 and 256
- **sample_sizes**: All values must be positive and ≤100
- **epochs**: Must be between 1 and 100
- **learning_rate**: Must be between 0.0001 and 0.1
- **batch_size**: Must be between 32 and 1024
- **tolerance**: Must be between 0.0001 and 0.01

## Best Practices

### For Quick Prototyping
```python
config = GraphSAGEConfig(
    sample_sizes=[10],      # 1-hop only
    epochs=5,               # Fewer epochs
    batch_size=256          # Larger batches
)
```

### For Production
```python
config = GraphSAGEConfig(
    sample_sizes=[25, 10],  # 2-hop sampling
    epochs=15,              # More epochs
    batch_size=128,         # Balanced batch size
    learning_rate=0.005     # Lower learning rate
)
```

### For Large Graphs
```python
config = GraphSAGEConfig(
    sample_sizes=[10, 5],   # Smaller samples
    batch_size=64,          # Smaller batches
    epochs=10
)
```

### For Small Graphs
```python
config = GraphSAGEConfig(
    sample_sizes=[50, 25],  # Larger samples
    batch_size=256,         # Larger batches
    epochs=20
)
```

## Troubleshooting

### Training Too Slow
- Reduce `sample_sizes`: `[10]` instead of `[25, 10]`
- Increase `batch_size`: `256` instead of `128`
- Reduce `epochs`: `5` instead of `10`

### Training Unstable
- Reduce `learning_rate`: `0.001` instead of `0.01`
- Increase `batch_size`: `256` instead of `128`
- Try different `aggregator`: `"mean"` is most stable

### Poor Performance
- Increase `sample_sizes`: `[50, 25]` instead of `[25, 10]`
- Increase `epochs`: `20` instead of `10`
- Increase `embedding_dimension`: `128` instead of `64`

### Out of Memory
- Reduce `batch_size`: `64` instead of `128`
- Reduce `sample_sizes`: `[10, 5]` instead of `[25, 10]`
- Reduce `embedding_dimension`: `32` instead of `64`

## Examples

### Example 1: Custom Configuration
```python
from graphsage_config import GraphSAGEConfig

config = GraphSAGEConfig(
    aggregator="pool",
    embedding_dimension=128,
    sample_sizes=[50, 25, 10],
    epochs=20,
    learning_rate=0.005
)

config.validate()
print(config)
```

### Example 2: Load and Modify
```python
from graphsage_config import get_config_from_env

# Load from environment
config = get_config_from_env()

# Modify for experimentation
config.epochs = 15
config.learning_rate = 0.005

# Validate changes
config.validate()
```

### Example 3: Save and Load
```python
from graphsage_config import GraphSAGEConfig

# Create and save
config = GraphSAGEConfig(embedding_dimension=128)
json_str = config.to_json()

with open("config.json", "w") as f:
    f.write(json_str)

# Load later
with open("config.json", "r") as f:
    json_str = f.read()

config = GraphSAGEConfig.from_json(json_str)
```

## Integration with Training

```python
from graphsage_config import get_config_from_env
from graphdatascience import GraphDataScience

# Load configuration
config = get_config_from_env()
config.validate()

# Use with Neo4j GDS
gds = GraphDataScience("bolt://localhost:7687", auth=("neo4j", "password"))

train_result = gds.beta.graphSage.train(
    graph_name="laps_graph",
    model_name="pit_sage_model",
    feature_properties=["lap_seconds", "lap_delta", "tire_age"],
    aggregator=config.aggregator,
    activation_function=config.activation_function,
    embedding_dimension=config.embedding_dimension,
    sample_sizes=config.sample_sizes,
    epochs=config.epochs,
    learning_rate=config.learning_rate,
    batch_size=config.batch_size,
    tolerance=config.tolerance,
    random_seed=config.random_seed
)
```

## See Also

- [GraphSAGE Model Standards](.kiro/steering/graphsage-model-standards.md)
- [Training Guide](.kiro/specs/graphsage-model-comparison/QUICK_START_GUIDE.md)
- [Neo4j GDS Documentation](https://neo4j.com/docs/graph-data-science/current/)
