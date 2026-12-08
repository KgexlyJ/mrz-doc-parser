# Architecture Overview

This project follows the **Boundary Architecture Rules** with strict inward dependencies (`CLI -> Application -> Adapters -> Ports -> Domain`).

## Layer Responsibilities

1. **Domain (`src/domain/`)**: Pure business entities, ICAO Doc 9303 MRZ parsers (`TD1`, `TD2`, `TD3`), modulo-10 checksums, OCR-B twin heuristic correction, visual OCR hint extraction, deterministic cross-validation, and flat CSV row mapping. Zero I/O, zero network calls, zero computer-vision or ML runtime imports.
2. **Ports (`src/ports/`)**: Abstract `typing.Protocol` contracts required by the application layer (`ImagePreprocessorPort`, `CameraCapturePort`, `OCREnginePort`, `MRZDetectorPort`, `LLMValidatorPort`, `ResultExporterPort`).
3. **Adapters (`src/adapters/`)**: Concrete implementations for OpenCV/Pillow image I/O and preprocessing, UVC/USB camera capture (`cv2.VideoCapture`), RapidOCR (ONNX Runtime), FastMRZ, local-only Ollama (`httpx` restricted to loopback hosts), and UTF-8 BOM CSV file export.
4. **Application (`src/application/`)**: Orchestrates the MRZ-first multi-pass parsing pipeline (for both files and in-memory camera frames) and continuous standby loop gating on strict ICAO checksums. Depends purely on Ports and Domain.
5. **CLI & Composition Root (`src/cli/`, `main.py`)**: Handles CLI argument parsing, console HUD formatting, JSON/CSV output writing, and composition root wiring.

## Dependency & Data Flow Diagram

```mermaid
flowchart TD
    MAIN["Entrypoint: main.py"] --> CLI["CLI Layer: src/cli/*.py"]
    CLI --> APP["Application: src/application/*.py"]
    CLI --> CV_ADAPT["Adapter: OpenCVPreprocessor"]
    CLI --> CAM_ADAPT["Adapter: OpenCVCameraAdapter"]
    CLI --> OCR_ADAPT["Adapter: RapidOCRAdapter"]
    CLI --> MRZ_ADAPT["FastMRZAdapter / OllamaLLMAdapter"]
    CLI --> EXP_ADAPT["Adapter: CSVResultExporter"]

    APP --> PORTS["Ports: src/ports/*.py"]
    APP --> DOMAIN["Domain: src/domain/*.py"]

    CV_ADAPT --> PORTS
    CAM_ADAPT --> PORTS
    OCR_ADAPT --> PORTS
    EXP_ADAPT --> PORTS

    CV_ADAPT --> DOMAIN
    OCR_ADAPT --> DOMAIN
    EXP_ADAPT --> DOMAIN
    PORTS --> DOMAIN
```

## Parsing Pipeline Flow

```mermaid
flowchart LR
    IMG["Input Image"] --> PRE["OpenCV Preprocessing (1600px cap, crop, deskew, CLAHE)"]
    PRE --> S1["Stage 1: MRZ-First RapidOCR on bottom 40% crop"]
    S1 -->|Valid ICAO checksums| VAL["Deterministic / Local Ollama Validation"]
    S1 -->|Invalid| S2A["Stage 2a: FastMRZ fallback"]
    S2A -->|Invalid| S2B["Stage 2b: MRZ crop sharpen + Otsu / Adaptive / Glare Suppression / Sauvola"]
    S2B -->|Invalid| S2C["Stage 2c: Full-page OCR + multipass fallback"]
    S2A -->|Valid| VAL
    S2B -->|Valid| VAL
    S2C --> VAL
    VAL --> OUT["JSON / CSV Output"]
```

<!-- AUTO-GENERATED:START -->
### Generated Data Contracts (`PassportParseResult` JSON Schema)

> Do not edit manually. Regenerated via `scripts/generate_schema_docs.py`.

```json
{
  "$defs": {
    "DocumentType": {
      "enum": [
        "passport_td3",
        "id_card_td1",
        "id_card_td2",
        "unknown"
      ],
      "title": "DocumentType",
      "type": "string"
    },
    "ExtractedFields": {
      "properties": {
        "date_of_birth": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Date of birth (YYYY-MM-DD)",
          "title": "Date Of Birth"
        },
        "document_number": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Document number",
          "title": "Document Number"
        },
        "document_series": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Document series (when separable)",
          "title": "Document Series"
        },
        "full_document_number": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Combined full document number",
          "title": "Full Document Number"
        },
        "full_name": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Full name (surname, given names, patronymic)",
          "title": "Full Name"
        },
        "given_names": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Given name(s)",
          "title": "Given Names"
        },
        "mrz_raw": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Raw MRZ lines joined with newline",
          "title": "Mrz Raw"
        },
        "nationality": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Nationality (3-letter ICAO code)",
          "title": "Nationality"
        },
        "patronymic": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Patronymic (if present)",
          "title": "Patronymic"
        },
        "surname": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "Family name / surname",
          "title": "Surname"
        }
      },
      "title": "ExtractedFields",
      "type": "object"
    },
    "MRZData": {
      "properties": {
        "checksum_details": {
          "additionalProperties": {
            "type": "boolean"
          },
          "title": "Checksum Details",
          "type": "object"
        },
        "checksums_valid": {
          "default": false,
          "title": "Checksums Valid",
          "type": "boolean"
        },
        "corrections": {
          "items": {
            "type": "string"
          },
          "title": "Corrections",
          "type": "array"
        },
        "date_of_birth": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "ISO 8601 YYYY-MM-DD",
          "title": "Date Of Birth"
        },
        "document_code": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Document Code"
        },
        "document_number": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Document Number"
        },
        "expiry_date": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "description": "ISO 8601 YYYY-MM-DD",
          "title": "Expiry Date"
        },
        "format": {
          "default": "UNKNOWN",
          "description": "ICAO 9303 MRZ format: TD1, TD2, TD3, or UNKNOWN",
          "title": "Format",
          "type": "string"
        },
        "given_names": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Given Names"
        },
        "issuing_country": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Issuing Country"
        },
        "nationality": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Nationality"
        },
        "optional_data": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Optional Data"
        },
        "raw_lines": {
          "items": {
            "type": "string"
          },
          "title": "Raw Lines",
          "type": "array"
        },
        "sex": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Sex"
        },
        "surname": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Surname"
        }
      },
      "title": "MRZData",
      "type": "object"
    },
    "ValidationReport": {
      "properties": {
        "confidence": {
          "default": 0.0,
          "maximum": 1.0,
          "minimum": 0.0,
          "title": "Confidence",
          "type": "number"
        },
        "corrections": {
          "items": {
            "type": "string"
          },
          "title": "Corrections",
          "type": "array"
        },
        "is_valid": {
          "default": false,
          "title": "Is Valid",
          "type": "boolean"
        },
        "llm_model": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "default": null,
          "title": "Llm Model"
        },
        "used_llm": {
          "default": false,
          "title": "Used Llm",
          "type": "boolean"
        },
        "warnings": {
          "items": {
            "type": "string"
          },
          "title": "Warnings",
          "type": "array"
        }
      },
      "title": "ValidationReport",
      "type": "object"
    }
  },
  "properties": {
    "document_type": {
      "$ref": "#/$defs/DocumentType",
      "default": "unknown"
    },
    "fields": {
      "$ref": "#/$defs/ExtractedFields"
    },
    "mrz": {
      "anyOf": [
        {
          "$ref": "#/$defs/MRZData"
        },
        {
          "type": "null"
        }
      ],
      "default": null
    },
    "ocr_text_lines": {
      "items": {
        "type": "string"
      },
      "title": "Ocr Text Lines",
      "type": "array"
    },
    "source_file": {
      "title": "Source File",
      "type": "string"
    },
    "validation": {
      "$ref": "#/$defs/ValidationReport"
    }
  },
  "required": [
    "source_file"
  ],
  "title": "PassportParseResult",
  "type": "object"
}
```
<!-- AUTO-GENERATED:END -->
