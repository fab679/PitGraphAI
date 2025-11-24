#!/bin/bash
# PitGraph AI - Setup Script
# Handles initial setup, data loading, and model training

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "=========================================="
echo "PitGraph AI - Setup"
echo "=========================================="
echo

# Check if running in Docker
if [ -f /.dockerenv ]; then
    IN_DOCKER=true
    echo -e "${BLUE}Running inside Docker container${NC}"
else
    IN_DOCKER=false
    echo -e "${BLUE}Running on host system${NC}"
fi
echo

# Function to run Python scripts with uv
run_script() {
    if command -v uv &> /dev/null; then
        uv run python "$@"
    else
        python "$@"
    fi
}

# Step 1: Check environment configuration
echo "=========================================="
echo "Step 1: Checking Configuration"
echo "=========================================="

if [ ! -f ".env" ]; then
    echo -e "${YELLOW}⚠ .env file not found${NC}"
    if [ -f ".env.example" ]; then
        echo "Creating .env from .env.example..."
        cp .env.example .env
        echo -e "${YELLOW}⚠ Please edit .env with your Neo4j Sandbox credentials${NC}"
        echo "  1. Go to https://sandbox.neo4j.com"
        echo "  2. Create a blank sandbox"
        echo "  3. Update .env with your credentials"
        exit 1
    else
        echo -e "${RED}✗ .env.example not found${NC}"
        exit 1
    fi
fi

echo -e "${GREEN}✓ Configuration file found${NC}"
echo

# Step 2: Check Neo4j connection
echo "=========================================="
echo "Step 2: Testing Neo4j Connection"
echo "=========================================="

# Source environment variables
set -a
source .env
set +a

if [ -z "$NEO4J_URI" ] || [ -z "$NEO4J_PASSWORD" ]; then
    echo -e "${RED}✗ Neo4j credentials not configured${NC}"
    echo "  Please update .env with your Neo4j Sandbox credentials"
    exit 1
fi

echo "Testing connection to Neo4j..."
if run_script -c "from db import get_gds_client; get_gds_client()" 2>/dev/null; then
    echo -e "${GREEN}✓ Neo4j connection successful${NC}"
else
    echo -e "${RED}✗ Cannot connect to Neo4j${NC}"
    echo
    echo "Please ensure:"
    echo "  1. Neo4j Sandbox is running"
    echo "  2. Credentials in .env are correct"
    echo "  3. Internet connection is available"
    exit 1
fi
echo

# Step 3: Check for data files
echo "=========================================="
echo "Step 3: Checking Data Files"
echo "=========================================="

if [ ! -d "data/VIR/Race 1" ]; then
    echo -e "${RED}✗ Data directory not found: data/VIR/Race 1${NC}"
    echo "  Please ensure race data files are in place"
    exit 1
fi

DATA_FILES=(
    "data/VIR/Race 1/vir_lap_time_R1.csv"
    "data/VIR/Race 1/vir_lap_start_R1.csv"
    "data/VIR/Race 1/vir_lap_end_R1.csv"
)

for file in "${DATA_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo -e "${RED}✗ Missing data file: $file${NC}"
        exit 1
    fi
done

echo -e "${GREEN}✓ All data files found${NC}"
echo

# Step 4: Load data into Neo4j
echo "=========================================="
echo "Step 4: Loading Data into Neo4j"
echo "=========================================="

# Ask if user wants to clear existing data
if [ "$IN_DOCKER" = false ]; then
    read -p "Clear existing data in Neo4j before loading? [y/N]: " clear_choice
else
    # In Docker, default to clearing
    clear_choice="y"
fi

if [[ $clear_choice =~ ^[Yy]$ ]]; then
    echo "Loading data with --clear flag..."
    run_script scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1" --clear
else
    echo "Loading data (will append to existing)..."
    run_script scripts/etl_pitgraph.py --data-dir "./data/VIR/Race 1"
fi

echo -e "${GREEN}✓ Data loaded successfully${NC}"
echo

# Step 5: Train models
echo "=========================================="
echo "Step 5: Training Models"
echo "=========================================="

echo "Training baseline model..."
run_script scripts/train_baseline.py
echo -e "${GREEN}✓ Baseline model trained${NC}"
echo

echo "Training GraphSAGE embeddings..."
run_script scripts/train_graphsage.py --graph-name race_graph --model-name pit_sage_model
echo -e "${GREEN}✓ GraphSAGE embeddings generated${NC}"
echo

echo "Training GraphSAGE classifier..."
run_script scripts/train_graphsage_classifier.py
echo -e "${GREEN}✓ GraphSAGE classifier trained${NC}"
echo

echo "Comparing models..."
run_script scripts/compare_models.py --output results/model_comparison.json
echo -e "${GREEN}✓ Model comparison completed${NC}"
echo

# Step 6: Verify setup
echo "=========================================="
echo "Step 6: Verifying Setup"
echo "=========================================="

# Check if models exist
if [ -f "models/baseline_model.pkl" ]; then
    echo -e "${GREEN}✓ Baseline model found${NC}"
else
    echo -e "${YELLOW}⚠ Baseline model not found${NC}"
fi

if [ -f "models/graphsage_model.pkl" ]; then
    echo -e "${GREEN}✓ GraphSAGE model found${NC}"
else
    echo -e "${YELLOW}⚠ GraphSAGE model not found${NC}"
fi

if [ -f "results/model_comparison.json" ]; then
    echo -e "${GREEN}✓ Model comparison results found${NC}"
else
    echo -e "${YELLOW}⚠ Model comparison results not found${NC}"
fi

echo

# Final message
echo "=========================================="
echo -e "${GREEN}Setup Complete!${NC}"
echo "=========================================="
echo
echo "Next steps:"
if [ "$IN_DOCKER" = true ]; then
    echo "  The application will start automatically"
else
    echo "  Run: ./startup.sh"
    echo "  Or with Docker: docker-compose up --build"
fi
echo
echo "Access points:"
echo "  Dashboard: http://localhost:8501"
echo "  API:       http://localhost:8000"
echo "  API Docs:  http://localhost:8000/docs"
echo
