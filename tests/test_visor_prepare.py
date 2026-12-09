import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_visor_subset.py"
_SPEC = importlib.util.spec_from_file_location("prepare_visor_subset", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_contact_target = _MODULE._contact_target
_largest_mask = _MODULE._largest_mask


def test_contact_target_uses_majority_relation():
    contacts = {
        10: [{"hand": "right hand", "label": "bread"}],
        11: [{"hand": "right hand", "label": "cereal bag"}],
        12: [{"hand": "left hand", "label": "cereal bag"}],
    }
    label, selected = _contact_target(contacts, 10, 12, "auto")
    assert label == "cereal bag"
    assert len(selected) == 3


def test_contact_target_rejects_ambiguous_relation():
    contacts = {
        10: [{"hand": "right hand", "label": "bread"}],
        11: [{"hand": "right hand", "label": "cereal bag"}],
    }
    with pytest.raises(ValueError, match="ambiguous"):
        _contact_target(contacts, 10, 11, "auto")


def test_dense_polygons_are_scaled_from_annotation_canvas():
    mask = _largest_mask(
        [[[[0, 0], [10, 0], [10, 10], [0, 10]]]],
        (100, 200),
        (10, 10),
    )
    ys, xs = np.where(mask > 0)
    assert (int(xs.min()), int(ys.min())) == (0, 0)
    assert xs.max() >= 195
    assert ys.max() >= 95
