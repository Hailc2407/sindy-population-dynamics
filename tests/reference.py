"""Reference values and data location shared by the tests."""
import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference_results"
PELTS = ROOT / "data" / "lynx_hare.csv"


def reference_table(name: str) -> list[dict]:
    with open(REFERENCE / name) as f:
        return list(csv.DictReader(f))


def reference_json(name: str) -> dict:
    return json.loads((REFERENCE / name).read_text())


requires_pelts = pytest.mark.skipif(not PELTS.exists(), reason="run experiments/lynx_hare_data.py first")
