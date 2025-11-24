#!/bin/bash
# PitGraph AI - Startup Script
# Starts API and Dashboard services

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "=========================================="
echo "PitGraph AI - Startup"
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

# Check if setup has been run
echo "Checking setup status..."

if [ ! -f "models/baseline_model.pkl" ] || [ ! -f "models/graphsage_model.pkl" ]; then
    echo -e "${YELLOW}⚠ Models not found. Running setup first...${NC}"
    echo
    ./setup.sh
    echo
fi

echo -e "${GREEN}✓ Setup verified${NC}"
echo

# Start services
echo "=========================================="
echo "Starting Services"
echo "=========================================="

# Check if .env exists
if [ ! -f ".env" ]; then
    echo -e "${RED}✗ .env file not found${NC}"
    echo "  Please run ./setup.sh first"
    exit 1
fi

# Source environment variables
set -a
source .env
set +a

# Start API service
echo "Starting API service..."
echo "  API will be available at: http://localhost:8000"
echo "  API docs at: http://localhost:8000/docs"

if [ "$IN_DOCKER" = true ]; then
    # In Docker, run both services in foreground with proper signal handling
    echo -e "${GREEN}✓ Starting services in Docker mode${NC}"
    echo
    
    # Start API in background
    if command -v uv &> /dev/null; then
        uv run uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
    else
        uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
    fi
    API_PID=$!
    
    # Wait for API to be ready
    echo "Waiting for API to be ready..."
    MAX_RETRIES=30
    RETRY_COUNT=0
    while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
        if curl -s http://localhost:8000/health > /dev/null 2>&1; then
            echo -e "${GREEN}✓ API started successfully${NC}"
            break
        fi
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
            echo -e "${RED}✗ API failed to start after ${MAX_RETRIES} seconds${NC}"
            kill $API_PID 2>/dev/null
            exit 1
        fi
        sleep 1
    done
    echo
    
    # Start Streamlit in foreground
    echo "Starting Streamlit dashboard..."
    echo "  Dashboard will be available at: http://localhost:8501"
    
    if command -v uv &> /dev/null; then
        uv run streamlit run scripts/app_streamlit.py --server.port 8501 --server.address 0.0.0.0
    else
        streamlit run scripts/app_streamlit.py --server.port 8501 --server.address 0.0.0.0
    fi
    
else
    # On host, run in background with process management
    if command -v uv &> /dev/null; then
        uv run uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
    else
        uvicorn scripts.serve_api:app --host 0.0.0.0 --port 8000 &
    fi
    API_PID=$!
    
    # Wait for API to be ready
    echo "Waiting for API to be ready..."
    MAX_RETRIES=30
    RETRY_COUNT=0
    while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
        if curl -s http://localhost:8000/health > /dev/null 2>&1; then
            echo -e "${GREEN}✓ API started successfully${NC}"
            break
        fi
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
            echo -e "${RED}✗ API failed to start after ${MAX_RETRIES} seconds${NC}"
            kill $API_PID 2>/dev/null
            exit 1
        fi
        sleep 1
    done
    echo
    
    echo "Starting Streamlit dashboard..."
    echo "  Dashboard will be available at: http://localhost:8501"
    
    if command -v uv &> /dev/null; then
        uv run streamlit run scripts/app_streamlit.py --server.port 8501 --server.address 0.0.0.0 &
    else
        streamlit run scripts/app_streamlit.py --server.port 8501 --server.address 0.0.0.0 &
    fi
    DASH_PID=$!
    sleep 3
    echo -e "${GREEN}✓ Dashboard started${NC}"
    echo
    
    # Display service info
    echo "=========================================="
    echo -e "${GREEN}Services Running${NC}"
    echo "=========================================="
    echo "  API:       http://localhost:8000"
    echo "  API Docs:  http://localhost:8000/docs"
    echo "  Dashboard: http://localhost:8501"
    echo
    echo "Press Ctrl+C to stop all services"
    echo
    
    # Trap Ctrl+C to cleanup
    trap "echo; echo 'Stopping services...'; kill $API_PID $DASH_PID 2>/dev/null; echo 'Services stopped'; exit 0" INT
    
    # Wait for user interrupt
    wait
fi
