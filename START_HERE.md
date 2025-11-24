# 🏁 PitGraph AI - START HERE

**Quick start guide for judges/evaluators**

## What is PitGraph AI?

Real-time race strategy optimization using graph data science and machine learning to predict optimal pit stop windows.

## Prerequisites (5 minutes)

1. **Python 3.9+**
   ```bash
   python3 --version
   ```

2. **UV Package Manager**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. **Neo4j Sandbox** (free account)
   - Go to [sandbox.neo4j.com](https://sandbox.neo4j.com)
   - Create account
   - Create "Blank Sandbox" with **GDS plugin**

## Setup (5 minutes)

### 1. Run Setup Script

```bash
./setup.sh
```

This installs everything automatically using UV and `pyproject.toml`.

**Note:** This project uses `pyproject.toml` for dependency management, not `requirements.txt`.

### 2. Configure Neo4j Sandbox

Edit `.env` with your sandbox credentials:

```bash
NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_sandbox_password
```

Get these from your Neo4j Sandbox dashboard.

### 3. Test Connection

```bash
source .venv/bin/activate
python3 -c "from db import get_gds_client; get_gds_client()"
```

Should print: `✓ Connected!`

## Run System (20 minutes)

### Option 1: Complete Pipeline (Recommended)

```bash
./startup.sh
```

Select option **1** (Complete Pipeline)

This will:
1. Import race data to Neo4j (~5 min)
2. Run graph algorithms (~3 min)
3. Train models (~7 min)
4. Start API and Dashboard (~instant)

### Option 2: Manual Steps

```bash
# 1. Import data
python scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1"

# 2. Run graph algorithms
python scripts/run_gds_pipeline.py --graph-name race_graph

# 3. Train models
python scripts/train_baseline.py
python scripts/train_graphsage.py --graph-name race_graph
python scripts/train_graphsage.py --train-classifier
python scripts/compare_models.py --output results/comparison_results.json

# 4. Start services
uvicorn scripts.serve_api:app --port 8000 &
streamlit run scripts/app_streamlit.py
```

## Test System (10 minutes)

### Test API

```bash
# Health check
curl http://localhost:8000/health

# Get recommendation
curl "http://localhost:8000/recommend?car=72&lap=14&model=baseline"

# Compare models
curl "http://localhost:8000/compare?car=72&lap=14"

# View metrics
curl http://localhost:8000/models/metrics
```

### Test Dashboard

Open http://localhost:8501

Test these features:
- [ ] Race statistics display
- [ ] Get pit recommendation (car 72, lap 14)
- [ ] Race Flow visualization
- [ ] Pit Strategy visualization
- [ ] Communities visualization
- [ ] Model Comparison tab
- [ ] Performance Metrics tab

## Expected Results

### Data Import
- ✅ ~2000 laps imported
- ✅ ~30 cars imported

### Model Training
- ✅ Baseline AUC: ~0.74
- ✅ GraphSAGE AUC: ~0.81
- ✅ Improvement: ~10%

### API
- ✅ All endpoints respond
- ✅ Predictions work
- ✅ Models compare correctly

### Dashboard
- ✅ All tabs load
- ✅ Visualizations render
- ✅ Model comparison works

## Success Criteria

✅ **PASS** if:
- Data imports without errors
- Models train successfully
- GraphSAGE outperforms baseline
- API responds correctly
- Dashboard displays all features

## Troubleshooting

### Can't connect to Neo4j?
- Check sandbox is running at sandbox.neo4j.com
- Verify URI format: `neo4j+s://...` (with `+s`)
- Check password is correct

### Setup script fails?
- Ensure UV is installed: `uv --version`
- Check Python 3.9+: `python3 --version`

### Models not training?
- Ensure data is imported first
- Check Neo4j connection
- Verify GDS plugin is enabled

## Documentation

For detailed information:

- **Setup**: `docs/SETUP_GUIDE.md`
- **Testing**: `docs/TESTING_README.md`
- **Quick Reference**: `docs/QUICK_TEST_CARD.md`
- **Complete Guide**: `docs/E2E_TESTING_GUIDE.md`

## Time Estimate

- Setup: 10 minutes
- Run system: 20 minutes
- Test system: 10 minutes

**Total: ~40 minutes**

## Support

If you encounter issues:
1. Check `docs/SETUP_GUIDE.md` troubleshooting section
2. Verify Neo4j Sandbox is running
3. Check `.env` configuration
4. Ensure all prerequisites installed

---

**Ready to start? Run `./setup.sh` now! 🚀**
