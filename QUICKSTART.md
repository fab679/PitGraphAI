# PitGraph AI - Quick Start for Judges ⚡

## 3-Minute Setup with Docker

### Step 1: Neo4j Sandbox (1 minute)
1. Go to https://sandbox.neo4j.com
2. Sign in (free account)
3. Create "Blank Sandbox"
4. Copy credentials:
   - URI: `neo4j+s://xxxxx.databases.neo4j.io`
   - Password: (shown on screen)

### Step 2: Configure (30 seconds)
```bash
cp .env.example .env
```

Edit `.env`:
```
NEO4J_URI=neo4j+s://your-id.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

### Step 3: Run Everything with Docker (1 minute)
```bash
docker-compose up --build
```

**That's it!** Docker will automatically:
- ✅ Load race data into Neo4j
- ✅ Train all 3 models (Baseline, GraphSAGE, Hybrid)
- ✅ Generate model comparison
- ✅ Start API and Dashboard

### Step 4: Access (immediate)
- **Dashboard**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

---

## Alternative: Local Setup

### Option 1: Automated (Recommended)
```bash
# Configure Neo4j
cp .env.example .env
# Edit .env with your credentials

# Run setup (loads data + trains models)
./setup.sh

# Start services
./startup.sh
```

### Option 2: Manual Steps
```bash
# 1. Load data
uv run python scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1"

# 2. Train models
uv run python scripts/train_baseline.py
uv run python scripts/train_graphsage.py --graph-name race_graph
uv run python scripts/train_graphsage_classifier.py
uv run python scripts/compare_models.py

# 3. Start services
uv run uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
uv run streamlit run scripts/app_streamlit.py
```

---

## Try These Test Cases

### 1. Models Agree
- Car: **13**, Lap: **4**
- Result: Both recommend "continue"
- Difference: 6.87%

### 2. Models Disagree (Most Interesting!)
- Car: **31**, Lap: **4**
- Result: Baseline says pit (68%), GraphSAGE says continue (45%)
- Difference: **23.23%** (largest disagreement)

### 3. Strong Agreement
- Car: **7**, Lap: **22**
- Result: Both strongly recommend "continue"
- Difference: 4.51%

---

## Quick API Test

```bash
# Compare models for Car 31, Lap 4
curl "http://localhost:8000/compare?car=31&lap=4"

# Get recommendation with GraphSAGE
curl "http://localhost:8000/recommend?car=31&lap=4&model=graphsage"

# View model metrics
curl "http://localhost:8000/models/metrics"
```

---

## What You'll See

- **3 Models**: Baseline, GraphSAGE, Hybrid
- **Pit Probabilities**: 0-100% likelihood of beneficial pit
- **Model Agreement**: When models agree vs disagree
- **Reasoning**: Why each recommendation was made
- **Performance Metrics**: Model comparison results

---

## Key Insight

When models **disagree by >20%**, it signals **high uncertainty** - this is valuable information for race engineers!

---

## Stopping the Application

### Docker:
```bash
docker-compose down
```

### Local:
Press `Ctrl+C` in the terminal

---

## Troubleshooting

### Connection Issues
```bash
# Check Docker logs
docker-compose logs -f

# Verify Neo4j credentials
cat .env
```

### Port Conflicts
Edit `docker-compose.yml` to change ports:
```yaml
ports:
  - "8080:8000"  # Change 8080 to any available port
  - "8502:8501"  # Change 8502 to any available port
```

### Need Help?
- Check logs: `docker-compose logs`
- See full guide: `DEMO_SETUP.md`
- API docs: http://localhost:8000/docs

---

**That's it! You're ready to explore PitGraph AI** 🏁

**Total Setup Time: 3 minutes with Docker** ⚡
