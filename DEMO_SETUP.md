# PitGraph AI - Demo Setup for Judges

## Quick Start (5 Minutes)

### Prerequisites
- Docker and Docker Compose installed
- Neo4j Sandbox account (free at sandbox.neo4j.com)

### Step 1: Get Neo4j Sandbox Credentials

1. Go to https://sandbox.neo4j.com
2. Create a new sandbox (select "Blank Sandbox")
3. Note your connection details:
   - Connection URI (e.g., `neo4j+s://xxxxx.databases.neo4j.io`)
   - Username (usually `neo4j`)
   - Password (provided by sandbox)

### Step 2: Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your Neo4j Sandbox credentials
nano .env  # or use your preferred editor
```

Update these values in `.env`:
```
NEO4J_URI=neo4j+s://your-sandbox-id.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_sandbox_password
```

### Step 3: Load Data and Train Models

```bash
# Load race data into Neo4j
python scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1"

# Train baseline model
python scripts/train_baseline.py

# Train GraphSAGE embeddings
python scripts/train_graphsage.py --graph-name race_graph --model-name pit_sage_model

# Train GraphSAGE classifier
python scripts/train_graphsage_classifier.py

# Compare models
python scripts/compare_models.py --output results/model_comparison.json
```

### Step 4: Run with Docker

```bash
# Build and start the application
docker-compose up --build

# Or run in detached mode
docker-compose up -d --build
```

### Step 5: Access the Application

- **Dashboard**: http://localhost:8501
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

## Testing the Application

### Try These Test Cases

1. **Car 13, Lap 4** - Models agree
2. **Car 7, Lap 22** - Models agree strongly
3. **Car 31, Lap 4** - Models disagree (most interesting!)

### API Examples

```bash
# Get recommendation (baseline model)
curl "http://localhost:8000/recommend?car=13&lap=4&model=baseline"

# Get recommendation (GraphSAGE model)
curl "http://localhost:8000/recommend?car=31&lap=4&model=graphsage"

# Compare models
curl "http://localhost:8000/compare?car=31&lap=4"

# View model metrics
curl "http://localhost:8000/models/metrics"
```

## Stopping the Application

```bash
# Stop containers
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

## Troubleshooting

### Connection Issues
- Verify Neo4j Sandbox is running
- Check credentials in `.env` file
- Ensure firewall allows outbound connections

### Port Conflicts
If ports 8000 or 8501 are in use, edit `docker-compose.yml`:
```yaml
ports:
  - "8080:8000"  # Change 8080 to any available port
  - "8502:8501"  # Change 8502 to any available port
```

### Container Logs
```bash
# View logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f pitgraph-ai
```

## Architecture

```
┌─────────────────┐
│  Docker         │
│  Container      │
│                 │
│  ┌───────────┐  │
│  │ FastAPI   │  │ ──► Port 8000
│  └───────────┘  │
│                 │
│  ┌───────────┐  │
│  │ Streamlit │  │ ──► Port 8501
│  └───────────┘  │
│                 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Neo4j Sandbox  │
│  (Cloud)        │
└─────────────────┘
```

## What's Included

- **3 ML Models**: Baseline (FastRP), GraphSAGE, Hybrid
- **REST API**: FastAPI with 5 endpoints
- **Dashboard**: Streamlit web interface
- **Pre-trained Models**: Ready to use
- **Sample Data**: GR Cup race data

## Support

For issues or questions:
- Check logs: `docker-compose logs`
- Review API docs: http://localhost:8000/docs
- See PROJECT_STORY.md for technical details
