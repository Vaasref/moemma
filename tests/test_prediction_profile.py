import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from moemma.runtime.prediction_profile import calibrate, export, first_remote, load, winners

pytestmark = pytest.mark.nogpu


def test_remap_filters_primary_tail_and_padding():
    rank = np.array([4, 3, 0, 1, 2])
    ids = np.array([[0, 2, 1], [-1, -1, -1], [4, 1, -1]])
    result = first_remote(ids, rank, 2, 4)
    assert result.tolist() == [3, -1, 2]


def test_top_vote_breaks_ties_by_source_rank():
    choices, counts = winners(np.array([[5, 3, 3, 5, -1], [-1]*5]))
    assert choices.tolist() == [5, -1]
    assert counts.tolist() == [2, 0]


def test_export_holdout_and_model_validation(tmp_path):
    trace = tmp_path / "trace.safetensors"
    path = tmp_path / "routing.safetensors"
    config = tmp_path / "config.json"
    config.write_text("{}")
    meta = dict(model=str(tmp_path), layers=json.dumps(["a", "b", "c"]))
    placement = np.tile(np.arange(8), (3, 1))
    data = np.zeros((3, 3, 32, 2), dtype=np.int16)
    data[:, :, :, 1] = 1
    data[2, :, :, 1] = 6
    data[2, -1, :, 0] = 3
    save_file(dict(placement=placement, calibration=data), trace, metadata=meta)
    export(trace, path, 1)
    profile = load(path, tmp_path)
    assert profile.validation[2, 0, 0, 0] == 3
    assert profile.candidates[2, 1, 1, :3].tolist() == [0, 6, -1]
    choices = calibrate(profile, placement, 4, 3)
    assert len(choices) == 1
    assert choices[0].target == 2 and choices[0].hits == 32
    assert not calibrate(profile, placement, 4, 2)
    config.write_text('{"different":true}')
    with pytest.raises(ValueError, match="Incompatible"):
        load(path, tmp_path)


def test_budget_responds_to_transfer_cost():
    from moemma.runtime.prediction_profile import Cost, Choice
    choice = Choice(1, "near", 2, 10, 20, .1, np.empty(0))
    fast = Cost(.1, .01, .1, 100)
    slow = Cost(.5, .01, .1, 100)
    assert fast.fit([choice], 3) == [choice]
    assert not slow.fit([choice], 3)
