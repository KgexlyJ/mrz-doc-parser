# Project Roadmap: Local ID & Passport Parser (Privacy-First)

Development plan for evolving the CLI parser into an autonomous hotel check-in workstation optimized for CPU-only office PCs under EU GDPR compliance.

---

## Current State (MVP — v0.1)

- [x] Python 3.12 CLI supporting single-file and batch directory processing.
- [x] CV preprocessing: EXIF orientation normalization, CLAHE contrast enhancement, contour crop, and deskew.
- [x] ICAO 9303 MRZ recognition (`TD1` / `TD2` / `TD3`) via `FastMRZ` + `RapidOCR` (ONNX Runtime).
- [x] Deterministic ICAO modulo-10 checksum verification (weights 7-3-1).
- [x] Structured exports (`JSON`, `CSV`).
- [x] Optional local LLM semantic validation fallback (`Ollama` / `qwen2.5:3b`).

---

## Phase 1: CPU Optimization ("Potato PC Edition")

*Goal: keep CPU-only recognition latency below 0.5 seconds per document without NPU/GPU.*

- [x] **Input Resolution Cap:** Automatic downscale to max 1600px on longest side before running detectors.
- [x] **Two-Stage Crop (MRZ-First):** Crop the lower document third (MRZ zone) and run `RapidOCR` on the crop first.
- [x] **OCR-B Twin Heuristic Corrector:** Deterministic `O <-> 0`, `I <-> 1`, `S <-> 5`, `B <-> 8` resolution verified by check digits.
- [x] **Deterministic Multi-Pass Fallback:** Sharpening + Otsu / Adaptive thresholding pass on checksum failure before calling LLM.

---

## Phase 2: Full EU ID Card Support (VIZ — Visual Inspection Zone)

*Goal: extract fields from the front side of plastic ID cards without an MRZ.*

- [ ] **ID-1 Format Normalization (ISO/IEC 7810):** Perspective warp to fixed aspect ratio (85.60 x 53.98 mm / 1012 x 638 px).
- [ ] **Anchor-Based Field Extraction:** Fuzzy matching (`rapidfuzz`) of EU field labels and geometric region extraction.
- [ ] **Country-Specific Format Validators:** Regex masks for Czech, Slovak, German, Polish, and Spanish IDs.
- [ ] **Date Sanity Checks:** Calendar validity and plausible age bounds (0-120 years) in Pydantic schemas.

---

## Phase 3: Hands-Free Capture (USB / Document Camera)

- [ ] **Direct USB Camera Capture (`cv2.VideoCapture`):** Support standard UVC document and web cameras.
- [ ] **Zero-Click Auto-Trigger:** Motion detection + Laplacian focus variance check over 400 ms stable window.
- [ ] **Audio & Visual Feedback:** System beep on valid checksums and status highlight.

---

## Phase 4: Hotel Workflow Integration

- [ ] **Printable Registration Form Generator:** Populate police/guest registration PDF templates for silent printing.
- [ ] **Clipboard / Auto-Type Helper:** Hotkey-driven field typing into hotel PMS or border police web forms.
- [ ] **Local REST API (FastAPI):** Loopback-only `POST /api/v1/scan` endpoint for kiosk/PMS integration.

---

## Phase 5: Packaging & Benchmarks

- [ ] **Benchmarks & Regression Dataset:** Latency/accuracy matrix across hardware and synthetic anonymized fixtures.
- [ ] **Standalone Windows Bundle:** Single-executable packaging via PyInstaller / Nuitka.
- [ ] **Portfolio Demo:** Short workflow GIF and GDPR zero-disk-retention documentation.
