# PitGraph AI - Quick Test Card

**For Judges/Evaluators - Complete System Test in ~35 Minutes**

## Prerequisites (5 min)

```bash
# 1. Start Neo4j
docker compose up -d

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure .env
cp .env.example .env
# Edit .env with your Neo4j credentials
```

## Test Sequence

### 1. Data Import (5 min)
```bash
python scripts/etl_pitgraph.py --data-dir ./data/VIR/Race\ 1
```
✅ Expected: ~2000 laps, ~30 cars imported

### 2. Graph Algorithms (3 min)
```bash
python scripts/run_gds_pipeline.py --graph-name race_graph
```
✅ Expected: FastRP, Louvain, Centrality completed

### 3. Train Models (5 min)
```bash
python scripts/train_baseline.py
python scripts/train_graphsage.py --graph-name race_graph
python scripts/train_graphsage.py --train-classifier
```
✅ Expected: Baseline AUC ~0.74, GraphSAGE AUC ~0.81

### 4. Compare Models (2 min)
```bash
python scripts/compare_models.py --output results/comparison_results.json
```
✅ Expected: GraphSAGE shows ~10% improvement

### 5. Test API (5 min)
```bash
# Terminal 1: Start API
uvicorn scripts.serve_api:app --reload --port 8000

# Terminal 2: Test endpoints
curl http://localhost:8000/health
curl "http://localhost:8000/recommend?car=72&lap=14&model=baseline"
curl "http://localhost:8000/recommend?car=72&lap=14&model=graphsage"
curl "http://localhost:8000/compare?car=72&lap=14"
curl http://localhost:8000/models/metrics
```
✅ Expected: All endpoints respond correctly

### 6. Test Dashboard (10 min)
```bash
# Terminal 3: Start dashboard
streamlit run scripts/app_streamlit.py
```

Open http://localhost:8501 and test:
- [ ] Race statistics display
- [ ] Get recommendation (car 72, lap 14)
- [ ] Race Flow visualization
- [ ] Pit Strategy visualization
- [ ] Communities visualization
- [ ] Model Comparison tab
- [ ] Performance Metrics tab

✅ Expected: All features work, visualizations render

## Success Criteria

✅ **PASS** if all of the following work:
- Data import completes
- Models train successfully
- GraphSAGE > Baseline performance
- API responds to all endpoints
- Dashboard displays all features

## Quick Validation

```bash
# Check data
echo "MATCH (n) RETURN labels(n), count(n)" | cypher-shell

# Check models
ls -la models/

# Check results
cat results/comparison_results.json | python -m json.tool

# Check API
curl -s http://localhost:8000/health | python -m json.tool
```

## Troubleshooting

**Neo4j not connecting?**
```bash
docker ps  # Check Neo4j is running
python -c "from db import get_gds_client; get_gds_client()"
```

**Models not loading?**
```bash
ls models/  # Check files exist
python scripts/train_baseline.py  # Retrain
```

**Dashboard not loading?**
```bash
curl http://localhost:8000/health  # Check API is running
```

## Full Documentation

- **Detailed Guide:** E2E_TESTING_GUIDE.md
- **Checklist:** TESTING_CHECKLIST.md
- **Overview:** TESTING_README.md

---

**Total Time: ~35 minutes | All test files removed for clean evaluation**
