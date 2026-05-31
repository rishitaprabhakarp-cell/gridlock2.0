"""Add project root to sys.path when running scripts from subfolders."""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/ is one level below project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def setup() -> Path:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return PROJECT_ROOT
