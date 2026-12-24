"""Run the full offline demo: python3 run_demo.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from flashcards.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["demo", "--data", str(ROOT / "data"), "--out", str(ROOT / "outputs")]))
