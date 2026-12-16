"""Rebuild the extension and its matched replication tables."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project.cli import extension_main

if __name__ == "__main__":
    extension_main()
