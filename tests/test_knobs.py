import pytest

import app.detector.ctd_mask as ctd_mask
import app.detector.kiuyha_detector as kiuyha
import app.parameters as parameters
from app.knobs import KNOBS, knob


def test_every_knob_starts_inside_its_range_and_names_its_step():
    for entry in KNOBS.values():
        assert entry.low <= entry.default <= entry.high, entry.name
        assert entry.low < entry.high, entry.name
        assert entry.stage in {"detect", "mask", "fill"}, entry.name
        assert entry.doc, entry.name


def test_an_unknown_knob_is_an_error():
    with pytest.raises(KeyError):
        knob("mask.unknown")
