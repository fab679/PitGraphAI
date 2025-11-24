# PitGraph AI - Quick Start Guide

Get up and running with PitGraph AI in under 10 minutes.

## Prerequisites

- Python 3.10 or higher
- Neo4j Aura account (free tier) or local Neo4j with GDS plugin
- 2GB free disk space
- Internet connection

## Step 1: Installation (2 minutes)

### Clone and Install

```bash
# Clone repository
git clone <repository-url>
cd pitgraphai

# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

## Step 2: Configure Neo4j (3 minutes)

### Option A: Neo4j Aura (Recommended)

1. Go to https://neo4j.com/cloud/aura/
2. Sign up for free account
3. Create a new instance (select "Free" tier)
4. Save your credentials (URI, username, password)

### Option B: Local Neo4j with Docker

```bash
# Start Neo4j with GDS plugin
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  -e NEO4J_PLUGINS='["graph-data-science"]' \
  neo4j:5.15-enterprise
```

## Step 3: Configure Environment (1 minute)

```bash
# Copy example environment file
cp .env.example .env

# Edit with your Neo4j credentials
nano .env
```

Update these values in `.env`:
```bash
NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io  # Your Aura URI
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
```

## Step 4: Load Race Data (2 minutes)

```bash
# Run ETL pipeline to load data
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1
```

Expected output:
```
INFO - Starting ETL pipeline...
INFO - ✓ Loaded 1847 lap records
INFO - ✓ Created 30 Car nodes
INFO - ✓ Created 1847 Lap nodes
INFO - ✓ Running GDS pipeline...
INFO - ✓ FastRP embeddings computed
INFO - ✓ Communities detected
INFO - ETL pipeline completed successfully
```

## Step 5: Train Model (1 minute)

```bash
# Train baseline ML model
python scripts/train_baseline.py
```

Expected output:
```
INFO - Loading training data...
INFO - ✓ Loaded 1847 samples with 69 features
INFO - Training model...
INFO - Model Evaluation:
INFO -   AUC: 0.742
INFO -   Precision: 0.68
INFO - ✓ Model saved to models/baseline_model.pkl
```

## Step 6: Start Services (1 minute)

### Terminal 1: Start API

```bash
python scripts/serve_api.py
```

You should see:
```
INFO - Starting PitGraph AI API Service
INFO - ✓ Model loaded: LogisticRegression
INFO - ✓ Connected to Neo4j
INFO - API Service Ready
INFO: Uvicorn running on http://0.0.0.0:8000
```

### Terminal 2: Start Dashboard

```bash
streamlit run scripts/app_streamlit.py
```

Browser will open automatically at http://localhost:8501

## Step 7: Test the System

### Test API

```bash
# Health check
curl http://localhost:8000/health

# Get recommendation
curl "http://localhost:8000/recommend?car=72&lap=14"
```

### Test Dashboard

1. Open http://localhost:8501 in browser
2. Enter car number: `72`
3. Enter lap number: `14`
4. Click "Get Recommendation"
5. View pit probability and reasoning

## Quick Verification Checklist

✅ Neo4j connection successful  
✅ Data loaded (1800+ laps)  
✅ Model trained (AUC > 0.7)  
✅ API responding (http://localhost:8000/health)  
✅ Dashboard accessible (http://localhost:8501)  

## Common Issues

### Issue: "Model file not found"

**Solution:**
```bash
python scripts/train_baseline.py
```

### Issue: "Neo4j connection failed"

**Solutions:**
1. Check Neo4j is running: `docker ps` (if using Docker)
2. Verify credentials in `.env`
3. Test connection:
   ```python
   from graphdatascience import GraphDataScience
   gds = GraphDataScience("bolt://localhost:7687", auth=("neo4j", "password"))
   gds.run_cypher("RETURN 1")
   ```

### Issue: "No data found for car"

**Solution:** Load data first:
```bash
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1
```

### Issue: "Graph embeddings not available"

**Solution:** The GDS pipeline runs automatically during ETL. If missing, re-run ETL:
```bash
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1
```

## Next Steps

### Explore the API

Visit http://localhost:8000/docs for interactive API documentation.

### Analyze Different Cars

```bash
# Get all laps for car 42
curl http://localhost:8000/car/42/laps

# Get recommendation for car 88 at lap 20
curl "http://localhost:8000/recommend?car=88&lap=20"
```

### Load More Race Data

```bash
# Load Race 2 data
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 2
```

### Run Tests

```bash
# Run all tests
pytest

# Run specific test suite
pytest test_api_integration.py -v
```

### Explore Visualizations

```bash
# Open Jupyter notebook
jupyter notebook examples/visualization_demo.ipynb
```

## Performance Tips

1. **Use Neo4j Aura**: Better performance than local Docker
2. **Limit visualization nodes**: Keep under 5,000 for responsiveness
3. **Cache API responses**: Implement client-side caching for 5-10 seconds
4. **Monitor logs**: Check `logs/pitgraph.log` for performance issues

## Development Workflow

```bash
# 1. Make code changes
nano scripts/serve_api.py

# 2. Run tests
pytest

# 3. Restart API (if running)
# Press Ctrl+C in API terminal, then:
python scripts/serve_api.py

# 4. Test changes
curl "http://localhost:8000/recommend?car=72&lap=14"
```

## Getting Help

- **API Documentation**: http://localhost:8000/docs
- **Logs**: `tail -f logs/pitgraph.log`
- **Examples**: See `docs/API_EXAMPLES.md`
- **Visualization**: See `examples/visualization_demo.ipynb`

## What's Next?

Now that you have PitGraph AI running:

1. **Explore the Dashboard**: Try different cars and laps
2. **Analyze Patterns**: Look for optimal pit windows
3. **Compare Strategies**: Analyze different cars' pit strategies
4. **Visualize Graphs**: Use the visualization notebook
5. **Integrate**: Use the API in your own applications

## Full Demo Script

Run everything in sequence:

```bash
#!/bin/bash

# Setup
cp .env.example .env
echo "⚠ Edit .env with your Neo4j credentials, then press Enter"
read

# Load data
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1

# Train model
python scripts/train_baseline.py

# Start services (in background)
python scripts/serve_api.py &
API_PID=$!

sleep 5  # Wait for API to start

# Test API
curl http://localhost:8000/health
curl "http://localhost:8000/recommend?car=72&lap=14"

# Start dashboard
streamlit run scripts/app_streamlit.py

# Cleanup on exit
kill $API_PID
```

---

**Congratulations! You're now running PitGraph AI. 🏁**

For detailed documentation, see:
- [README.md](../README.md) - Full documentation
- [API_EXAMPLES.md](API_EXAMPLES.md) - API usage examples
- [examples/visualization_demo.ipynb](../examples/visualization_demo.ipynb) - Visualization guide
