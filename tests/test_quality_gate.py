"""Model-quality gate: fails if the saved results fall below the bar.

Runs only when reports/metrics.json exists (i.e. after `make evaluate`).
"""

import json

import pytest

from plantdx.config import REPORTS_DIR

METRICS = REPORTS_DIR / "metrics.json"
pytestmark = pytest.mark.skipif(not METRICS.exists(), reason="run `make evaluate` first")


def load():
    return json.loads(METRICS.read_text())


def test_lab_accuracy_is_high():
    assert load()["field_ready"]["lab"]["accuracy"] > 0.95


def test_field_training_beats_lab_only_on_real_photos():
    m = load()
    assert m["field_ready"]["field"]["accuracy"] > m["lab_only"]["field"]["accuracy"]
