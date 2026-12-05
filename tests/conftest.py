"""Shared test setup: project path, headless plotting and a small demo dataset."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.data_cleaning import clean_dataset  # noqa: E402
from src.data_loader import generate_synthetic_sample, load_csv  # noqa: E402


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory):
    """A freshly generated synthetic CSV in a temporary folder (the real sample is untouched)."""
    path = tmp_path_factory.mktemp("data") / "sample.csv"
    generate_synthetic_sample(path, seed=7, start="2022-01-01", end="2023-06-30")
    return path


@pytest.fixture(scope="session")
def cleaned_sample(sample_csv):
    raw, _ = load_csv(sample_csv)
    cleaned, _ = clean_dataset(raw)
    return cleaned
