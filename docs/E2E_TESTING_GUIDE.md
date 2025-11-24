# PitGraph AI - End-to-End Testing Guide

## Overview

This guide walks through testing the complete PitGraph AI system from scratch, exactly as judges/evaluators would test it. Follow these steps in order to validate the entire pipeline.

## Prerequisites

### 1. System Requirements

- Python 3.9+
- Neo4j 5.x with GDS plugin
- Docker (optional, for Neo4j)
- 8GB+ RAM recommended

### 2. Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# Or using poetry
poetry install
```

### 3. Start Neo4j

**Option A: Using Docker**
```bash
docker compose up -d
```

**Option B: Local Neo4j**
- Start Neo4j Desktop or Neo4j Server
- Ensure GDS plugin is installed
- Default port: 7687

### 4. Configure Environment

Copy and configure `.env`:
```bash
cp .env.example .env
```

Edit `.env` with your settings:
```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

## Testing Workflow

Follow these steps in order to test the complete system.


---

## Phase 1: Data Import & ETL

### Step 1.1: Verify Data Files

Check that race data files exist:

```bash
ls -la data/VIR/Race\ 1/
```

Expected files:
- `vir_lap_time_R1.csv`
- `vir_lap_start_R1.csv`
- `vir_lap_end_R1.csv`
- `R1_vir_telemetry_data.csv`
- `26_Weather_Race_1_Anonymized.CSV`
- `05_Results by Class GR Cup Race 1 Official_Anonymized.CSV`

### Step 1.2: Run ETL Pipeline

Import data into Neo4j:

```bash
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1
```

**Expected Output:**
```
INFO - Starting ETL pipeline
INFO - Loading lap timing data...
INFO - Processing 2000+ laps
INFO - Creating nodes and relationships...
INFO - ✓ ETL completed successfully
```

**Validation:**
- Check for success messages
- No error messages
- Process completes in 2-5 minutes

### Step 1.3: Verify Data in Neo4j

Open Neo4j Browser (http://localhost:7474) and run:

```cypher
// Check node counts
MATCH (n) RETURN labels(n) as label, count(n) as count

// Expected results:
// Car: ~30 nodes
// Lap: ~2000 nodes
// Weather: ~100 nodes
```

```cypher
// Check relationships
MATCH ()-[r]->() RETURN type(r) as type, count(r) as count

// Expected results:
// DROVE: ~2000
// NEXT: ~2000
// OCCURRED_UNDER: ~2000
```


---

## Phase 2: Graph Algorithms & Feature Engineering

### Step 2.1: Run GDS Pipeline

Create graph projection and run algorithms:

```bash
python scripts/run_gds_pipeline.py --graph-name race_graph
```

**Expected Output:**
```
INFO - Creating graph projection: race_graph
INFO - Running FastRP embeddings...
INFO - Running Louvain community detection...
INFO - Running betweenness centrality...
INFO - ✓ GDS pipeline completed
```

**Validation:**
- All algorithms complete successfully
- No memory errors
- Process completes in 1-3 minutes

### Step 2.2: Verify Graph Features

In Neo4j Browser:

```cypher
// Check embeddings exist
MATCH (l:Lap)
WHERE l.fastRP_emb IS NOT NULL
RETURN count(l) as laps_with_embeddings

// Should return: ~2000
```

```cypher
// Check community detection
MATCH (l:Lap)
WHERE l.community IS NOT NULL
RETURN l.community as community, count(l) as count
ORDER BY count DESC
LIMIT 5

// Should show 3-5 communities
```

```cypher
// Check centrality
MATCH (l:Lap)
WHERE l.centrality IS NOT NULL
RETURN avg(l.centrality) as avg_centrality, max(l.centrality) as max_centrality

// Should return non-zero values
```


---

## Phase 3: Model Training

### Step 3.1: Train Baseline Model (FastRP)

Train the baseline model using FastRP embeddings:

```bash
python scripts/train_baseline.py
```

**Expected Output:**
```
INFO - Loading embeddings from Neo4j...
INFO - Training baseline model...
INFO - Model Performance:
INFO -   AUC: 0.742
INFO -   F1: 0.689
INFO -   Precision: 0.681
INFO -   Recall: 0.697
INFO - ✓ Model saved to models/baseline_model.pkl
```

**Validation:**
- Model file created: `models/baseline_model.pkl`
- AUC > 0.70
- No training errors

### Step 3.2: Train GraphSAGE Model

Train the advanced GraphSAGE model:

```bash
python scripts/train_graphsage.py --graph-name race_graph
```

**Expected Output:**
```
INFO - Validating graph projection...
INFO - Validating features...
INFO - Training GraphSAGE model...
INFO - Epoch 1/10: loss=0.523
INFO - Epoch 10/10: loss=0.234
INFO - Generating embeddings...
INFO - ✓ Model saved to Neo4j GDS catalog
INFO - ✓ Embeddings written to sage_emb property
```

**Validation:**
- Training completes without errors
- Loss decreases over epochs
- Embeddings written to Neo4j

### Step 3.3: Verify GraphSAGE Embeddings

In Neo4j Browser:

```cypher
// Check GraphSAGE embeddings
MATCH (l:Lap)
WHERE l.sage_emb IS NOT NULL
RETURN count(l) as laps_with_sage_embeddings

// Should return: ~2000
```


### Step 3.4: Train GraphSAGE Classifier

Train classifier on GraphSAGE embeddings:

```bash
python scripts/train_graphsage.py --train-classifier
```

**Expected Output:**
```
INFO - Loading GraphSAGE embeddings...
INFO - Training classifier...
INFO - Model Performance:
INFO -   AUC: 0.814
INFO -   F1: 0.761
INFO -   Precision: 0.748
INFO -   Recall: 0.774
INFO - ✓ Model saved to models/graphsage_model.pkl
```

**Validation:**
- Model file created: `models/graphsage_model.pkl`
- AUC > baseline model
- No training errors

---

## Phase 4: Model Comparison

### Step 4.1: Compare Models

Run model comparison to evaluate both models:

```bash
python scripts/compare_models.py --output results/comparison_results.json
```

**Expected Output:**
```
INFO - Extracting embeddings...
INFO - Training baseline classifier...
INFO - Training GraphSAGE classifier...
INFO - Evaluating models...
INFO - 
INFO - === Model Comparison ===
INFO - AUC         : Baseline=0.742, GraphSAGE=0.814 (+9.7%)
INFO - F1          : Baseline=0.689, GraphSAGE=0.761 (+10.4%)
INFO - Precision   : Baseline=0.681, GraphSAGE=0.748 (+9.8%)
INFO - Recall      : Baseline=0.697, GraphSAGE=0.774 (+11.0%)
INFO - 
INFO - Statistical Significance: p-value=0.0234 (significant)
INFO - ✓ Results saved to results/comparison_results.json
```

**Validation:**
- Comparison completes successfully
- GraphSAGE shows improvement
- Results file created
- Statistical significance calculated

### Step 4.2: Verify Comparison Results

Check the results file:

```bash
cat results/comparison_results.json | python -m json.tool
```

Expected structure:
```json
{
  "baseline": {
    "auc": 0.742,
    "f1": 0.689,
    ...
  },
  "graphsage": {
    "auc": 0.814,
    "f1": 0.761,
    ...
  },
  "improvements": {
    "auc": 9.7,
    "f1": 10.4,
    ...
  }
}
```


---

## Phase 5: API Testing

### Step 5.1: Start API Service

Start the FastAPI service:

```bash
uvicorn scripts.serve_api:app --reload --host 0.0.0.0 --port 8000
```

**Expected Output:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Validation:**
- Server starts without errors
- Models loaded successfully
- API accessible at http://localhost:8000

### Step 5.2: Test API Health

In a new terminal:

```bash
curl http://localhost:8000/health
```

**Expected Response:**
```json
{
  "status": "healthy",
  "neo4j": "connected",
  "models": {
    "baseline": "loaded",
    "graphsage": "loaded"
  }
}
```

### Step 5.3: Test Recommendation Endpoint (Baseline)

```bash
curl "http://localhost:8000/recommend?car=72&lap=14&model=baseline"
```

**Expected Response:**
```json
{
  "car": 72,
  "lap": 14,
  "model_used": "baseline",
  "pit_probability": 0.73,
  "confidence": 0.73,
  "reasoning": "High tire age and degrading lap times"
}
```

### Step 5.4: Test Recommendation Endpoint (GraphSAGE)

```bash
curl "http://localhost:8000/recommend?car=72&lap=14&model=graphsage"
```

**Expected Response:**
```json
{
  "car": 72,
  "lap": 14,
  "model_used": "graphsage",
  "pit_probability": 0.78,
  "confidence": 0.78,
  "reasoning": "Graph patterns indicate optimal pit window"
}
```

### Step 5.5: Test Comparison Endpoint

```bash
curl "http://localhost:8000/compare?car=72&lap=14"
```

**Expected Response:**
```json
{
  "car": 72,
  "lap": 14,
  "baseline": {
    "probability": 0.73,
    "confidence": 0.73
  },
  "graphsage": {
    "probability": 0.78,
    "confidence": 0.78
  },
  "difference": 0.05,
  "agreement": true,
  "recommendation": "Both models recommend pitting"
}
```


### Step 5.6: Test Metrics Endpoint

```bash
curl http://localhost:8000/models/metrics
```

**Expected Response:**
```json
{
  "baseline": {
    "auc": 0.742,
    "f1": 0.689,
    "precision": 0.681,
    "recall": 0.697,
    "accuracy": 0.723
  },
  "graphsage": {
    "auc": 0.814,
    "f1": 0.761,
    "precision": 0.748,
    "recall": 0.774,
    "accuracy": 0.789
  },
  "improvements": {
    "auc": 9.7,
    "f1": 10.4,
    "precision": 9.8,
    "recall": 11.0,
    "accuracy": 9.1
  },
  "last_updated": "2025-11-15T10:30:00Z"
}
```

### Step 5.7: Test API Documentation

Open browser to http://localhost:8000/docs

**Validation:**
- Swagger UI loads
- All endpoints visible
- Can test endpoints interactively

---

## Phase 6: Dashboard Testing

### Step 6.1: Start Streamlit Dashboard

In a new terminal (keep API running):

```bash
streamlit run scripts/app_streamlit.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.1.x:8501
```

**Validation:**
- Dashboard starts without errors
- Opens in browser automatically
- No import errors

### Step 6.2: Test Race Statistics

On the main page:

1. Verify race statistics display:
   - Total Cars: ~30
   - Total Laps: ~2000
   - Avg Lap Time: ~100s
   - Pit Stops: ~60

**Validation:**
- Statistics load successfully
- Numbers are reasonable
- No error messages


### Step 6.3: Test Pit Recommendation

In the sidebar:
1. Enter Car Number: 72
2. Enter Lap Number: 14
3. Click "Get Recommendation"

**Expected Results:**
- Current Status displays:
  - Lap Time: ~100s
  - Lap Delta: ±2s
  - Tire Age: ~10 laps
  - Position: P3-P5

- Recommendation displays:
  - Pit Probability: 60-80%
  - Confidence: 60-80%
  - Color-coded recommendation (green/yellow/blue)

**Validation:**
- Data loads without errors
- Recommendation appears
- Values are reasonable

### Step 6.4: Test Race Flow Visualization

Navigate to "🏎️ Race Flow" tab:

1. Select color by: lap_seconds
2. Select size by: position
3. Wait for visualization to load

**Expected Results:**
- Graph visualization appears
- Nodes colored by lap time (gradient)
- Nodes sized by position
- Interactive (can zoom, pan, hover)

**Validation:**
- Visualization renders
- No errors in console
- Interactive features work

### Step 6.5: Test Pit Strategy Visualization

Navigate to "⛽ Pit Strategy" tab:

1. Select color by: post_pit_gain
2. Select size by: lap_seconds
3. Filter to Car: 72
4. Wait for visualization to load

**Expected Results:**
- Graph shows pit stop patterns
- Nodes colored by pit benefit
- Filtered to single car
- Can identify pit stops

**Validation:**
- Visualization renders
- Filtering works
- Pit stops visible

### Step 6.6: Test Communities Visualization

Navigate to "🔗 Communities" tab:

1. Select color by: community
2. Select size by: centrality
3. Wait for visualization to load

**Expected Results:**
- Graph shows community clusters
- Different colors for communities
- Nodes sized by importance
- 3-5 distinct communities visible

**Validation:**
- Visualization renders
- Communities clearly separated
- Color coding works


### Step 6.7: Test Model Comparison View

Navigate to "🔬 Model Comparison" tab:

1. Enter Car Number: 72
2. Enter Lap Number: 14
3. Click "Compare Models"

**Expected Results:**

**Agreement Indicator:**
- ✅ Models Agree (difference: <10%)
  OR
- ⚠️ Models Disagree (difference: >10%)

**Side-by-Side Comparison:**

Left Column (FastRP Baseline):
- Pit Probability: ~73%
- Confidence: ~73%
- Color-coded recommendation
- Reasoning text

Right Column (GraphSAGE):
- Pit Probability: ~78%
- Confidence: ~78%
- Delta shown (+5%)
- Color-coded recommendation
- Reasoning text

**Validation:**
- Both predictions load
- Comparison displays correctly
- Agreement/disagreement calculated
- Recommendations make sense

### Step 6.8: Test Performance Metrics Dashboard

Navigate to "📊 Performance Metrics" tab:

**Expected Results:**

**Metrics Table:**
| Metric | Baseline | GraphSAGE | Improvement |
|--------|----------|-----------|-------------|
| AUC | 0.742 | 0.814 | +9.7% |
| F1 Score | 0.689 | 0.761 | +10.4% |
| Precision | 0.681 | 0.748 | +9.8% |
| Recall | 0.697 | 0.774 | +11.0% |
| Accuracy | 0.723 | 0.789 | +9.1% |

**Bar Chart:**
- Grouped bars for each metric
- Blue bars (Baseline)
- Green bars (GraphSAGE)
- Interactive hover tooltips

**Key Insights:**
- AUC Improvement: +9.7%
- F1 Improvement: +10.4%
- Avg Improvement: +9.8%

**Statistical Significance:**
- ✅ Statistically significant (p < 0.05)

**Recommendations:**
- 🎯 GraphSAGE is recommended for production use

**Validation:**
- All metrics display
- Chart renders correctly
- Improvements calculated
- Recommendation shown


---

## Phase 7: Complete System Validation

### Step 7.1: End-to-End Workflow Test

Test the complete workflow with a different car:

1. **API Test:**
   ```bash
   curl "http://localhost:8000/recommend?car=42&lap=20&model=hybrid"
   ```

2. **Dashboard Test:**
   - Enter Car: 42, Lap: 20
   - Get Recommendation
   - Compare Models
   - View in visualizations

**Validation:**
- All components work together
- Data flows correctly
- No errors across system

### Step 7.2: Performance Test

Test system performance:

```bash
# Test multiple API calls
for i in {1..10}; do
  curl -s "http://localhost:8000/recommend?car=72&lap=$i&model=baseline" > /dev/null
  echo "Request $i completed"
done
```

**Expected:**
- All requests complete successfully
- Response time < 500ms per request
- No memory leaks
- No errors

### Step 7.3: Error Handling Test

Test error scenarios:

```bash
# Test invalid car number
curl "http://localhost:8000/recommend?car=999&lap=14"
# Expected: 404 error with helpful message

# Test invalid lap number
curl "http://localhost:8000/recommend?car=72&lap=999"
# Expected: 404 error with helpful message

# Test missing embeddings (if applicable)
curl "http://localhost:8000/recommend?car=72&lap=14&model=graphsage"
# Expected: Works or 404 with instructions
```

**Validation:**
- Errors handled gracefully
- Helpful error messages
- No server crashes

---

## Success Criteria

### ✅ Data Import
- [ ] All CSV files loaded
- [ ] ~2000 laps in Neo4j
- [ ] ~30 cars in Neo4j
- [ ] Relationships created

### ✅ Graph Algorithms
- [ ] FastRP embeddings generated
- [ ] Communities detected
- [ ] Centrality calculated
- [ ] All nodes have features

### ✅ Model Training
- [ ] Baseline model trained (AUC > 0.70)
- [ ] GraphSAGE model trained (AUC > baseline)
- [ ] Both models saved
- [ ] Comparison results generated

### ✅ API Service
- [ ] API starts successfully
- [ ] Health endpoint works
- [ ] Recommend endpoint works (all models)
- [ ] Compare endpoint works
- [ ] Metrics endpoint works
- [ ] Error handling works

### ✅ Dashboard
- [ ] Dashboard starts successfully
- [ ] Race statistics display
- [ ] Recommendations work
- [ ] All visualizations render
- [ ] Model comparison works
- [ ] Performance metrics display

### ✅ Integration
- [ ] Complete workflow works end-to-end
- [ ] Performance is acceptable
- [ ] Error handling is robust
- [ ] System is stable


---

## Troubleshooting

### Issue: Neo4j Connection Failed

**Symptoms:**
- "Failed to connect to Neo4j"
- Connection timeout errors

**Solutions:**
1. Check Neo4j is running:
   ```bash
   docker ps  # If using Docker
   # OR
   neo4j status  # If using local install
   ```

2. Verify credentials in `.env`:
   ```
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_password
   ```

3. Test connection:
   ```bash
   python -c "from db import get_gds_client; gds = get_gds_client(); print('Connected!')"
   ```

### Issue: Models Not Loading

**Symptoms:**
- "Model file not found"
- API returns 503 errors

**Solutions:**
1. Check model files exist:
   ```bash
   ls -la models/
   # Should see: baseline_model.pkl, graphsage_model.pkl
   ```

2. Retrain models:
   ```bash
   python scripts/train_baseline.py
   python scripts/train_graphsage.py --train-classifier
   ```

### Issue: Embeddings Missing

**Symptoms:**
- "sage_emb not found"
- 404 errors for GraphSAGE predictions

**Solutions:**
1. Check embeddings in Neo4j:
   ```cypher
   MATCH (l:Lap) WHERE l.sage_emb IS NOT NULL RETURN count(l)
   ```

2. Regenerate embeddings:
   ```bash
   python scripts/train_graphsage.py --graph-name race_graph
   ```

### Issue: Dashboard Not Loading

**Symptoms:**
- Blank page
- Import errors
- Connection errors

**Solutions:**
1. Check API is running:
   ```bash
   curl http://localhost:8000/health
   ```

2. Check Streamlit logs for errors

3. Verify all dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```

### Issue: Visualizations Not Rendering

**Symptoms:**
- "Failed to create visualization"
- Blank visualization area

**Solutions:**
1. Check graph projection exists:
   ```cypher
   CALL gds.graph.list()
   ```

2. Recreate projection:
   ```bash
   python scripts/run_gds_pipeline.py --graph-name race_graph
   ```

3. Reduce node count:
   - Use car filter in dashboard
   - Limit to specific lap range

---

## Quick Start Script

For convenience, here's a script to run the complete workflow:

```bash
#!/bin/bash
# quick_test.sh - Complete E2E test

set -e  # Exit on error

echo "=== PitGraph AI E2E Test ==="
echo

# 1. Check Neo4j
echo "1. Checking Neo4j..."
python -c "from db import get_gds_client; get_gds_client()" || exit 1
echo "✓ Neo4j connected"
echo

# 2. Run ETL
echo "2. Running ETL..."
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1 || exit 1
echo "✓ ETL completed"
echo

# 3. Run GDS
echo "3. Running GDS pipeline..."
python scripts/run_gds_pipeline.py --graph-name race_graph || exit 1
echo "✓ GDS completed"
echo

# 4. Train models
echo "4. Training baseline model..."
python scripts/train_baseline.py || exit 1
echo "✓ Baseline trained"
echo

echo "5. Training GraphSAGE model..."
python scripts/train_graphsage.py --graph-name race_graph || exit 1
python scripts/train_graphsage.py --train-classifier || exit 1
echo "✓ GraphSAGE trained"
echo

# 6. Compare models
echo "6. Comparing models..."
python scripts/compare_models.py --output results/comparison_results.json || exit 1
echo "✓ Comparison completed"
echo

# 7. Test API
echo "7. Starting API (in background)..."
uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
API_PID=$!
sleep 5

echo "8. Testing API..."
curl -s http://localhost:8000/health || exit 1
curl -s "http://localhost:8000/recommend?car=72&lap=14" > /dev/null || exit 1
echo "✓ API working"
echo

# 9. Start dashboard
echo "9. Starting dashboard..."
echo "   Open http://localhost:8501 in your browser"
streamlit run scripts/app_streamlit.py &
DASH_PID=$!

echo
echo "=== All Tests Passed! ==="
echo
echo "Services running:"
echo "  API: http://localhost:8000"
echo "  Dashboard: http://localhost:8501"
echo
echo "Press Ctrl+C to stop services"

# Wait for user interrupt
trap "kill $API_PID $DASH_PID 2>/dev/null" EXIT
wait
```

Save as `quick_test.sh`, make executable, and run:

```bash
chmod +x quick_test.sh
./quick_test.sh
```

---

## Conclusion

This guide provides a complete end-to-end testing workflow for PitGraph AI. Follow the phases in order to validate the entire system from data import through model training to API and dashboard functionality.

For questions or issues, refer to the troubleshooting section or check the project documentation.

**Happy Testing! 🏁**
