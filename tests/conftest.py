import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flashcards.pipeline import load_notes  # noqa: E402


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def sample_notes():
    return load_notes((ROOT / "data").glob("*"))


@pytest.fixture()
def generator():
    from flashcards.generator import OfflineGenerator
    return OfflineGenerator()
