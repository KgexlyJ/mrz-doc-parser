from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def resolve_venv_python() -> str:
    """Locate project virtualenv Python across Windows and POSIX platforms."""
    candidates = [
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
        ROOT_DIR / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_venv_tool.py <module_or_script> [args...]", file=sys.stderr)
        return 2

    target = sys.argv[1]
    extra_args = sys.argv[2:]
    python_exe = resolve_venv_python()

    if target.endswith(".py"):
        cmd = [python_exe, target, *extra_args]
    else:
        cmd = [python_exe, "-m", target, *extra_args]

    completed = subprocess.run(cmd, cwd=ROOT_DIR, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
