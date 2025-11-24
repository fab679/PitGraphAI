# Testing Instructions for PitGraph AI

Quick guide to clone, setup, and test the PitGraph AI system from scratch.

## Prerequisites

- **Docker** and **Docker Compose** installed
- **Git** installed
- **Python 3.13+** (if running without Docker)
- **8GB RAM** minimum
- **10GB disk space** for Neo4j data

## Quick Start (5 Minutes)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/pitgraphai.git
cd pitgraphai
```

### 2. Start Neo4j Database

```bash
docker compose up -d
```

Wait 30 seconds for Neo4j to start, then verify:

```bash
docker compose ps
```

You should see `neo4j` running on ports 7474 (HTTP) and 7687 (Bolt).

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` if needed (default values work for local testing):

```bash
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

### 4. Install Dependencies

**Option A: Using UV (Recommended)**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate
```

**Option B: Using pip**

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

### 5. Load Race Data

```bash
python scripts/etl_pitgraph.py --data-dir "data/VIR/Race 1"
```

Expected output:
```
✓ Loaded 5 data files
✓ Created 2,847 nodes
✓ Created 5,694 relationships
✓ GDS pipeline completed
```

This takes ~2-3 minutes.

### 6. Train Baseline Model

```bash
python scripts/train_baseline.py
```

Expected output:
```
✓ Model trained: AUC=0.742
✓ Saved to models/baseline_model.pkl
```

### 7. Start the Dashboard

```bash
streamlit run scripts/app_streamlit.py
```

Open browser to: http://localhost:8501

You should see the PitGraph AI dashboard with:
- Race graph visualization
- Pit stop recommendations
- Model performance metrics

## Verification Tests

### Test 1: Database Connection

```bash
python -c "from db import get_gds_client; gds = get_gds_client(); print('✓ Connected to Neo4j')"
```

### Test 2: Check Graph Data

```bash
python -c "
from db import get_gds_client
with get_gds_client() as gds:
    result = gds.run_cypher('MATCH (n) RETURN count(n) as count')
    print(f'✓ Graph has {result.iloc[0][\"count\"]} nodes')
"
```

### Test 3: API Server

In a new terminal:

```bash
uvicorn scripts.serve_api:app --reload
```

Test the endpoint:

```bash
curl "http://localhost:8000/recommend?car=72&lap=14"
```

Expected response:
```json
{
  "car": 72,
  "lap": 14,
  "pit_probability": 0.73,
  "confidence": 0.73
}
```

### Test 4: Model Comparison

```bash
python scripts/compare_models.py
```

Expected output:
```
=== Model Comparison ===
AUC         : Baseline=0.742, GraphSAGE=0.814 (+9.7%)
F1          : Baseline=0.689, GraphSAGE=0.761 (+10.4%)
```

## Common Issues

### Issue: Neo4j won't start

**Solution:**
```bash
docker compose down -v
docker compose up -d
```

### Issue: "Connection refused" error

**Solution:** Wait 30 seconds for Neo4j to fully start:
```bash
docker compose logs neo4j | grep "Started"
```

### Issue: "No module named 'graphdatascience'"

**Solution:** Reinstall dependencies:
```bash
uv sync --reinstall
```

### Issue: ETL fails with "No lap timing data"

**Solution:** Verify data files exist:
```bash
ls -la "data/VIR/Race 1/"
```

You should see:
- `vir_lap_time_R1.csv` (required)
- `26_Weather_Race 1_Anonymized.CSV` (optional)
- `05_Results by Class GR Cup Race 1 Official_Anonymized.CSV` (optional)

## Full System Test

Run all components together:

```bash
# Terminal 1: Start Neo4j
docker compose up

# Terminal 2: Load data and train model
python scripts/etl_pitgraph.py --data-dir "data/VIR/Race 1"
python scripts/train_baseline.py

# Terminal 3: Start API
uvicorn scripts.serve_api:app --reload

# Terminal 4: Start Dashboard
streamlit run scripts/app_streamlit.py
```

Access:
- **Dashboard**: http://localhost:8501
- **API**: http://localhost:8000
- **Neo4j Browser**: http://localhost:7474 (user: neo4j, password: password)

## Performance Benchmarks

Expected performance on a modern laptop:

| Operation | Time | Notes |
|-----------|------|-------|
| Neo4j startup | 30s | First time only |
| ETL pipeline | 2-3 min | ~3,000 nodes |
| GDS algorithms | 30-60s | FastRP, Louvain, Centrality |
| Model training | 10-20s | Baseline LogisticRegression |
| GraphSAGE training | 2-5 min | Optional advanced model |
| API response | <100ms | Single prediction |
| Dashboard load | 2-3s | Initial render |

## Clean Up

To reset everything:

```bash
# Stop all services
docker compose down -v

# Remove virtual environment
rm -rf .venv

# Remove trained models
rm -f models/*.pkl

# Remove logs
rm -f logs/*.log
```

## Next Steps

After successful testing:

1. **Explore the Dashboard**: Try different car numbers and lap ranges
2. **Query Neo4j**: Open http://localhost:7474 and run Cypher queries
3. **Train GraphSAGE**: Run `python scripts/train_graphsage_classifier.py` for improved accuracy
4. **Customize**: Modify algorithms in `etl/gds_pipeline.py`

## Support

If you encounter issues:

1. Check logs: `docker compose logs neo4j`
2. Verify Python version: `python --version` (should be 3.13+)
3. Check disk space: `df -h`
4. Review error messages in terminal output

## Success Criteria

You've successfully tested PitGraph AI when:

- ✅ Neo4j is running and accessible
- ✅ ETL pipeline completes without errors
- ✅ Graph contains ~3,000 nodes and ~6,000 relationships
- ✅ Model achieves AUC > 0.70
- ✅ Dashboard displays race visualization
- ✅ API returns pit recommendations
- ✅ All verification tests pass

**Estimated total time: 10-15 minutes** (including downloads and data loading)
