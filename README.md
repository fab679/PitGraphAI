# PitGraph AI 🏁

**Real-time race strategy optimization using graph neural networks**

PitGraph AI predicts optimal pit stop timing by modeling race data as a graph and using machine learning to identify beneficial pit windows.

## 🎯 Features

- **3 ML Models**: Baseline (FastRP), GraphSAGE (GNN), and Hybrid
- **Real-Time API**: FastAPI service with multiple endpoints
- **Interactive Dashboard**: Streamlit web interface
- **Model Comparison**: See when models agree or disagree
- **Graph Database**: Neo4j with Graph Data Science algorithms

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- Neo4j Sandbox account (free at [sandbox.neo4j.com](https://sandbox.neo4j.com))

### Setup (3 minutes)

1. **Get Neo4j Sandbox credentials**
   - Create a blank sandbox at sandbox.neo4j.com
   - Note your connection URI and password

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your Neo4j Sandbox credentials
   ```

3. **Run with Docker** (automatically loads data and trains models)
   ```bash
   docker-compose up --build
   ```

4. **Access the application**
   - Dashboard: http://localhost:8501
   - API: http://localhost:8000
   - API Docs: http://localhost:8000/docs

**That's it!** Docker automatically handles data loading, model training, and service startup.

## 📊 Try It Out

### Test Cases

- **Car 13, Lap 4** - Models agree (continue strategy)
- **Car 7, Lap 22** - Strong agreement (continue strategy)
- **Car 31, Lap 4** - Models disagree 23% (most interesting!)

### API Examples

```bash
# Get recommendation
curl "http://localhost:8000/recommend?car=13&lap=4&model=baseline"

# Compare models
curl "http://localhost:8000/compare?car=31&lap=4"

# View metrics
curl "http://localhost:8000/models/metrics"
```

## 🏗️ Architecture

```
Race Data → Neo4j Graph → GDS Algorithms → ML Models → Predictions → Dashboard
```

### Technology Stack

- **Database**: Neo4j with GDS Plugin
- **ML**: scikit-learn, Neo4j GraphSAGE
- **Backend**: FastAPI, Python 3.11
- **Frontend**: Streamlit
- **Deployment**: Docker

## 📖 How It Works

1. **Graph Modeling**: Race data stored as connected nodes (laps, cars, weather)
2. **Graph Algorithms**: FastRP embeddings, Louvain clustering, centrality
3. **GraphSAGE Training**: Graph neural network learns from lap relationships
4. **Prediction**: Models predict if pit stop would be beneficial
5. **Comparison**: Multiple models provide robust recommendations

## 🎓 Key Insights

- **Fresh tires don't need changing**: All models agree on this pattern
- **Model disagreement is valuable**: Signals uncertainty and need for judgment
- **Graph structure matters**: GraphSAGE captures patterns baseline misses
- **Performance cluster 510**: Causes largest model disagreements

## 📁 Project Structure

```
pitgraphai/
├── scripts/           # Training and API scripts
├── etl/              # Data pipeline and features
├── data/             # Race data (GR Cup)
├── models/           # Trained models
├── results/          # Model comparison results
├── Dockerfile        # Docker configuration
└── docker-compose.yml
```

## 📊 Datasets Used

PitGraph AI uses GR Cup race data from Virginia International Raceway (VIR). The following datasets are loaded by the ETL pipeline:

### Required Dataset
- **`vir_lap_time_R1.csv`** ✅ **Required**
  - Lap timing data for all cars
  - Columns: `lap`, `vehicle_id`, `value` (lap time)
  - ~2,000+ lap records
  - Used to create Lap nodes and timing relationships

### Optional Datasets
- **`vir_lap_start_R1.csv`** - Lap start timestamps for temporal sequencing
- **`vir_lap_end_R1.csv`** - Lap end timestamps for temporal sequencing
- **`26_Weather_Race_1_Anonymized.CSV`** - Weather conditions (air temp, track temp, humidity, wind)
- **`05_Results by Class GR Cup Race 1 Official_Anonymized.CSV`** - Final race results and standings

### Dataset Notes
- Datasets are **not included** in the repository (see `.gitignore`)
- Only lap timing data is required; weather and results enhance predictions
- ETL pipeline automatically detects and loads available datasets
- Data location: `data/VIR/Race 1/`

### Data Source
Race data from GR Cup Racing Series - a spec series with identical Toyota GR86 cars, allowing focus on strategy optimization rather than vehicle performance differences.

## 🔧 Development

### Local Setup with UV

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Configure environment
cp .env.example .env
# Edit .env with Neo4j Sandbox credentials

# Run automated setup (loads data + trains models)
./setup.sh

# Start services
./startup.sh
```

### Manual Steps (if needed)

```bash
# Load data
uv run python scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1"

# Train models
uv run python scripts/train_baseline.py
uv run python scripts/train_graphsage.py --graph-name race_graph
uv run python scripts/train_graphsage_classifier.py
uv run python scripts/compare_models.py

# Start services
uv run uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
uv run streamlit run scripts/app_streamlit.py
```

## 📚 Documentation

- **DEMO_SETUP.md** - Detailed setup instructions
- **PROJECT_STORY.md** - Complete project story and challenges
- **RESULTS_EXPLAINED.md** - Analysis of test results
- **YOUTUBE_SCRIPT.md** - Video presentation script

## 🏆 Highlights

- Successfully implemented GraphSAGE on racing data
- Overcame property inconsistency challenges in heterogeneous graphs
- Built production-ready API and dashboard
- Achieved model comparison framework
- Identified interesting patterns (cluster 510 controversy)

## 🤝 Contributing

This is a demo project for educational purposes. Feel free to explore and learn!

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- Neo4j for excellent graph database and GDS library
- GR Cup Racing Series for race data
- Open source ML community

---

**Built with ❤️ for racing and graph machine learning**
