# Edge MRZ & Identity Document Parser (ICAO Doc 9303)

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Architecture: Hexagonal](https://img.shields.io/badge/architecture-Ports%20%26%20Adapters-emerald.svg)](ARCHITECTURE.md)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Privacy: Local-First](https://img.shields.io/badge/privacy-100%25%20Local%20(Zero%20Cloud)-blueviolet.svg)]()

Offline, privacy-first Python CLI system for real-time recognition and structured data extraction from international passports (**ICAO 9303 TD3**) and EU identity cards (**TD1 / TD2**). 

Engineered to eliminate manual data entry in hospitality and regulated environments (e.g., Czech Foreign Police / *Cizinecká policie* registration) using standard office hardware and commodity USB cameras instead of proprietary €2,000+ hardware scanners.

---

## 🏛️ Architectural Highlights

The system strictly enforces **Hexagonal Architecture (Ports & Adapters)** with boundary validation enforced via `importlinter`:

* **Pure Domain Layer (`src/domain/`):** Zero external dependencies, zero I/O. Deterministic ICAO 9303 parsers, Modulo 10 check-digit algorithms (weights `[7, 3, 1]`), OCR-B optical twin corrections (`O` vs `0`, `B` vs `8`), and ISO 3166-1 country code cross-validation.
* **Ports (`src/ports/`):** Formal `typing.Protocol` interfaces defining contracts for OCR engines, camera captures, image preprocessors, and exporters.
* **Adapters (`src/adapters/`):**
  * **Computer Vision:** OpenCV pipeline with CLAHE, Sauvola/Otsu binarization, quad perspective deskewing, and glare suppression.
  * **Inference Engines:** RapidOCR running on local ONNX Runtime + optional local Ollama LLM validation restricted strictly to localhost loopback.
  * **Hardware Integration:** Zero-click USB camera auto-trigger based on Laplacian focus estimation, frame delta stability, and multi-frame temporal consensus.
* **Data Flow & Documentation:** See [ARCHITECTURE.md](ARCHITECTURE.md) for full Mermaid flowcharts and data contracts.

---

## 🔒 Privacy by Design (Strict GDPR Compliance)

Designed specifically for sensitive identity workflows under EU GDPR regulations:
* **Zero Cloud Leakage:** 100% local execution. No frames, biometric data, or extracted strings ever leave localhost.
* **Transient Memory Footprint:** Camera frames are processed strictly in-memory and discarded upon validation.
* **Synthetic Testing:** Unit tests utilize programmatic synthetic document rendering (`tests/document_renderer.py`) without real personal data.

---

## 🚀 Quickstart

### Prerequisites
* Python 3.12+
* (Optional) Local [Ollama](https://ollama.com/) instance (`qwen2.5:3b`) for semantic heuristic validation.

### Setup

```bash
# Clone and setup virtual environment
git clone https://github.com/KgexlyJ/mrz-doc-parser.git
cd mrz-doc-parser

python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
pre-commit install
```

## Running Tests & Quality Gates

```bash
# Run deterministic unit & integration tests
pytest -v

# Run linters and architectural boundary verification
ruff check .
ruff format --check .
lint-imports
```

## 💻 CLI Usage

```bash
# Parse a single passport image with deterministic checks
python main.py data/samples/passport.jpg --no-llm

# Batch parse directory and export structured CSV
python main.py data/samples/ --no-llm --csv outputs/results.csv

# Real-time auto-capture from USB camera 0 with 4-frame temporal consensus
python main.py --camera 0 --no-llm --consensus-frames 4

# Headless camera capture for kiosk / background daemon integration
python main.py --camera 0 --no-preview --no-llm --csv outputs/results.csv
```

## ⚖️ Licensing & Commercial Inquiries

This project is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)**.

### What does this mean?
* **Open Source & Personal Use:** You are free to run, study, and modify this software for personal and open-source projects under the terms of the AGPLv3. Any derivative work or networked deployment must also be open-sourced under AGPLv3.
* **Commercial & Proprietary Deployments:** If you intend to integrate this engine into closed-source hotel software, proprietary PMS systems, or commercial kiosks without open-sourcing your stack under AGPLv3, a separate **Commercial Proprietary License** is required.

For commercial licensing terms, pilot integration, or custom B2B deployments, contact:

📧 **belogurovbogdan@gmail.com** 

🔗 **https://www.linkedin.com/in/bogdan-belogurov-b99331295/**
