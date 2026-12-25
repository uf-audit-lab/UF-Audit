# -*- coding: utf-8 -*-
"""UF-Audit (v1.0) — Unified CLI shim for reproducible ultrafiltration audits and external plant CSV analysis.

Usage:
    python uf_audit_cli.py --verify-all
    python uf_audit_cli.py audit --input <plant_1min.csv> --output-dir ./audit_out
    python uf_audit_cli.py --list
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uf_audit.cli import main

if __name__ == "__main__":
    sys.exit(main())
