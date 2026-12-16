"""Fetch WRDS via PostgreSQL or import a licensed CSV/ZIP export."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.data import main

if __name__ == "__main__":
    main()
