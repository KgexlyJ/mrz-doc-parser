# ID Parsing Tool (100% Local & Privacy-First)

Offline Python CLI tool for local recognition and structured data extraction from **passports** (ICAO 9303 TD3) and **EU identity cards** (ICAO 9303 TD1 / TD2).

## Prerequisites

- Python 3.12+
- Optional: local [Ollama](https://ollama.com/) instance running on `127.0.0.1` / `localhost` (e.g. `qwen2.5:3b`)

## Quickstart & Setup

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pre-commit install
```

### Linux / macOS / Termux (Bash)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

## Execution Commands Contract

### Windows (PowerShell)

- **RUN_COMMAND:** `.\.venv\Scripts\python.exe main.py data/samples/ --no-llm --csv outputs/results.csv`
- **TEST_COMMAND:** `.\.venv\Scripts\python.exe -m pytest -v`
- **LINT_COMMAND:** `.\.venv\Scripts\python.exe -m ruff check . ; .\.venv\Scripts\python.exe -m ruff format --check . ; .\.venv\Scripts\lint-imports.exe`

### Linux / macOS / Termux (Bash)

- **RUN_COMMAND:** `.venv/bin/python main.py data/samples/ --no-llm --csv outputs/results.csv`
- **TEST_COMMAND:** `.venv/bin/python -m pytest -v`
- **LINT_COMMAND:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check . && .venv/bin/lint-imports`

## CLI Usage Examples

```bash
# Check local Ollama availability
python main.py --check-ollama

# Parse a single image (local Ollama validation with deterministic fallback)
python main.py data/samples/passport.jpg

# Batch parse directory without LLM and export CSV
python main.py data/samples/ --no-llm --csv outputs/results.csv

# Batch parse directory and save JSON output
python main.py data/samples/ --no-llm -o outputs/result.json

# Save OpenCV intermediate debug images
python main.py data/samples/passport.jpg --save-debug debug_output/

# List available USB / UVC cameras
python main.py --list-cameras

# Capture from USB camera 0 with zero-click auto-trigger and 4-frame temporal consensus (or SPACE for manual capture)
python main.py --camera 0 --no-llm --consensus-frames 4

# Capture from USB camera 0 with custom auto-trigger thresholds or manual-only mode
python main.py --camera 0 --no-llm --motion-threshold 4.0 --focus-threshold 70.0 --stability-ms 400
python main.py --camera 0 --no-llm --no-auto-trigger --consensus-frames 1

# Headless capture from USB camera 0 (no preview window) and export CSV
python main.py --camera 0 --no-preview --no-llm --csv outputs/results.csv
```
