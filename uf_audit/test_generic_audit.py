"""Backward-compatible entry point delegating to tests/test_uf_audit.py."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_uf_audit  # noqa: E402

if __name__ == "__main__":
    sys.exit(test_uf_audit.main())
