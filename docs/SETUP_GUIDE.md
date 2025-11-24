# PitGraph AI - Setup Guide

Complete guide for setting up PitGraph AI with Neo4j Sandbox and UV package manager.

## Prerequisites

### 1. Python 3.9+

Check your Python version:
```bash
python3 --version
```

If you need to install Python:
- **macOS**: `brew install python@3.11`
- **Ubuntu/Debian**: `sudo apt install python3.11`
- **Windows**: Download from [python.org](https://www.python.org/downloads/)

### 2. UV Package Manager

UV is a fast Python package installer and resolver.

**Install UV:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Or visit: https://docs.astral.sh/uv/getting-started/installation/

**Verify installation:**
```bash
uv --version
```

### 3. Neo4j Sandbox Account

Create a free Neo4j Sandbox account at [sandbox.neo4j.com](https://sandbox.neo4j.com)

## Setup Steps

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd pitgraphai
```

### Step 2: Run Setup Script

```bash
chmod +x setup.sh
./setup.sh
```

The setup script will:
1. ✅ Check for UV package manager
2. ✅ Verify Python 3.9+
3. ✅ Create virtual environment (`.venv`)
4. ✅ Install all dependencies
5. ✅ Create project directories (`models/`, `results/`, `logs/`)
6. ✅ Create `.env` from `.env.example`
7. ✅ Test Neo4j connection

**Expected output:**
```
==========================================
PitGraph AI - Setup
==========================================

✓ UV is installed
✓ Python 3.9+ detected
✓ Virtual environment created
✓ Virtual environment activated
✓ Dependencies installed
✓ Directories created
✓ .env file exists
⚠ Could not connect to Neo4j
  Please configure .env with Neo4j Sandbox credentials

==========================================
Setup Complete!
==========================================
```

### Step 3: Create Neo4j Sandbox

1. Go to [sandbox.neo4j.com](https://sandbox.neo4j.com)
2. Sign in or create account
3. Click "New Project"
4. Select "Blank Sandbox"
5. **Important**: Enable "Graph Data Science" plugin
6. Click "Create"

Wait for sandbox to be created (~30 seconds).

### Step 4: Get Sandbox Credentials

Once your sandbox is ready:

1. Click on your sandbox
2. Copy the **Connection URI**:
   - Format: `neo4j+s://xxxxx.databases.neo4j.io`
   - Example: `neo4j+s://12345678.databases.neo4j.io`

3. Copy the **Password**:
   - Click "Show" next to password
   - Copy the password

4. Note the **Username** (always `neo4j`)

### Step 5: Configure Environment

Edit `.env` file:

```bash
nano .env
# or
vim .env
# or use your favorite editor
```

Update these values:

```bash
# Replace with your sandbox URI
NEO4J_URI=neo4j+s://12345678.databases.neo4j.io

# Username is always neo4j
NEO4J_USER=neo4j

# Replace with your sandbox password
NEO4J_PASSWORD=your_actual_password_here

# Database is always neo4j
NEO4J_DATABASE=neo4j
```

**Important Notes:**
- Use `neo4j+s://` (with `+s`) for secure connection
- Do NOT use `bolt://` for sandbox
- Password is case-sensitive
- No quotes around values

### Step 6: Test Connection

Test your Neo4j connection:

```bash
source .venv/bin/activate
python3 -c "from db import get_gds_client; gds = get_gds_client(); print('✓ Connected to Neo4j!')"
```

**Expected output:**
```
✓ Connected to Neo4j!
```

**If connection fails:**
- Check URI format (must be `neo4j+s://...`)
- Verify password is correct
- Ensure sandbox is running (check sandbox.neo4j.com)
- Check GDS plugin is enabled

## Verify Setup

### Check Virtual Environment

```bash
source .venv/bin/activate
python3 --version
which python3
```

Should show Python from `.venv/bin/python3`

### Check Dependencies

```bash
uv pip list | grep -E "(neo4j|streamlit|fastapi)"
```

Should show:
- neo4j
- graphdatascience
- neo4j-viz
- streamlit
- fastapi

**Note:** This project uses `pyproject.toml` for dependency management with UV, not `requirements.txt`.

### Check Directories

```bash
ls -la
```

Should see:
- `.venv/` - Virtual environment
- `models/` - For trained models
- `results/` - For comparison results
- `logs/` - For log files
- `.env` - Environment configuration

### Check Data Files

```bash
ls -la data/VIR/Race\ 1/
```

Should see:
- `vir_lap_time_R1.csv`
- `vir_lap_start_R1.csv`
- `vir_lap_end_R1.csv`
- `R1_vir_telemetry_data.csv`
- Weather and results files

## Next Steps

Once setup is complete:

1. **Run the system:**
   ```bash
   ./startup.sh
   ```

2. **Follow testing guide:**
   - See `docs/TESTING_README.md`
   - Or `docs/E2E_TESTING_GUIDE.md`

3. **Access services:**
   - API: http://localhost:8000
   - Dashboard: http://localhost:8501

## Troubleshooting

### UV Not Found

**Error:** `uv: command not found`

**Solution:**
```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Restart terminal or source profile
source ~/.bashrc  # or ~/.zshrc
```

### Python Version Too Old

**Error:** `Python 3.9+ required`

**Solution:**
```bash
# Install Python 3.11
# macOS
brew install python@3.11

# Ubuntu/Debian
sudo apt install python3.11

# Then retry setup
./setup.sh
```

### Neo4j Connection Failed

**Error:** `Cannot connect to Neo4j`

**Solutions:**

1. **Check sandbox is running:**
   - Go to sandbox.neo4j.com
   - Ensure sandbox status is "Running"
   - If stopped, click "Start"

2. **Verify URI format:**
   ```bash
   # Correct format for sandbox
   NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io
   
   # NOT bolt:// for sandbox
   ```

3. **Check password:**
   - Copy password again from sandbox
   - Ensure no extra spaces
   - Password is case-sensitive

4. **Test with cypher-shell:**
   ```bash
   cypher-shell -a neo4j+s://xxxxx.databases.neo4j.io \
                -u neo4j \
                -p your_password
   ```

### GDS Plugin Not Available

**Error:** `GDS procedures not found`

**Solution:**
1. Go to sandbox.neo4j.com
2. Delete current sandbox
3. Create new sandbox
4. **Enable "Graph Data Science" plugin**
5. Update `.env` with new credentials

### Virtual Environment Issues

**Error:** `Virtual environment not found`

**Solution:**
```bash
# Remove old venv
rm -rf .venv

# Recreate
uv venv

# Activate
source .venv/bin/activate

# Reinstall dependencies
uv sync
```

### Permission Denied on Scripts

**Error:** `Permission denied: ./setup.sh`

**Solution:**
```bash
chmod +x setup.sh startup.sh
./setup.sh
```

## Neo4j Sandbox Limits

Be aware of Neo4j Sandbox limitations:

- **Duration**: Sandbox expires after 3 days
- **Storage**: Limited to 50,000 nodes
- **Memory**: 2GB RAM
- **Concurrent queries**: Limited

For production use, consider:
- Neo4j Aura (cloud)
- Local Neo4j installation
- Neo4j Enterprise

## Support

For issues:
1. Check this troubleshooting section
2. Review `docs/TESTING_README.md`
3. Check Neo4j Sandbox status
4. Verify all prerequisites installed

## Summary

Setup checklist:
- [ ] Python 3.9+ installed
- [ ] UV package manager installed
- [ ] Repository cloned
- [ ] `./setup.sh` completed successfully
- [ ] Neo4j Sandbox created with GDS plugin
- [ ] `.env` configured with sandbox credentials
- [ ] Connection test passed
- [ ] Data files present

Once all items are checked, you're ready to run the system!

```bash
./startup.sh
```
