"""Offline evaluation entry point (kept for `make eval` and CI). Delegates to the v3 harness."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.run_all import main  # noqa: E402

if __name__ == "__main__":
    main()
