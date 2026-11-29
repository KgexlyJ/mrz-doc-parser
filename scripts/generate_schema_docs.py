from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.domain.schemas import PassportParseResult  # noqa: E402

START_MARKER = "<!-- AUTO-GENERATED:START -->"
END_MARKER = "<!-- AUTO-GENERATED:END -->"


def render_schema_markdown() -> str:
    """Render PassportParseResult JSON Schema from Pydantic model definitions."""
    schema = PassportParseResult.model_json_schema()
    schema_json = json.dumps(schema, indent=2, sort_keys=True)
    return "\n".join(
        [
            START_MARKER,
            "### Generated Data Contracts (`PassportParseResult` JSON Schema)",
            "",
            "> Do not edit manually. Regenerated via `scripts/generate_schema_docs.py`.",
            "",
            "```json",
            schema_json,
            "```",
            END_MARKER,
        ]
    )


def update_architecture_docs(arch_path: Path = Path("ARCHITECTURE.md")) -> bool:
    """Update the auto-generated schema block in ARCHITECTURE.md. Returns True if modified."""
    if not arch_path.exists():
        raise FileNotFoundError(f"Missing architecture file: {arch_path}")

    content = arch_path.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        raise ValueError(f"Missing {START_MARKER} / {END_MARKER} markers in {arch_path}")

    before, remainder = content.split(START_MARKER, maxsplit=1)
    _, after = remainder.split(END_MARKER, maxsplit=1)
    updated = before + render_schema_markdown() + after

    if updated == content:
        return False
    arch_path.write_text(updated, encoding="utf-8")
    return True


def main() -> int:
    changed = update_architecture_docs()
    if changed:
        print("Updated auto-generated schema block in ARCHITECTURE.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
