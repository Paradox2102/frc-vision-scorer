"""Model ABI checks independent of a checkpoint, stream or rental."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from web.mask_model import MaskModel  # noqa: E402


class Predictor:
    def __init__(self):
        self.model = self
        self.removed = []
        self.state = {
            "tracker_metadata": {"obj_ids_per_gpu": [np.array([3]), np.array([8, 12])]},
            "action_history": [
                {"type": "propagation_partial", "obj_ids": [1, 3, 8]},
                {"type": "remove", "obj_ids": [1]},
            ],
        }

    def _get_session(self, key):
        assert key == "active"
        return {"state": self.state}

    def handle_request(self, args):
        assert args["type"] == "remove_object"
        assert args["obj_id"] in (3, 8, 12)
        self.removed.append(args["obj_id"])

    def add_action_history(self, state, action_type, frame_idx, obj_ids):
        state["action_history"].append(
            {"type": action_type, "frame_idx": frame_idx, "obj_ids": obj_ids}
        )


@pytest.fixture
def predictor():
    wrapper = object.__new__(MaskModel)
    wrapper.model = Predictor()
    wrapper.session = "active"
    wrapper.sam2 = False
    wrapper.device = torch.device("cpu")
    wrapper.iterator = None
    return wrapper


def test_model_retirement_skips_objects_sam_already_evicted(predictor):
    assert predictor.dispatch("sam_retire", {"id": 1}) == {"refused": True}
    assert predictor.model.removed == []
    assert predictor.dispatch("sam_retire", {"id": 8}) == {}
    assert predictor.model.removed == [8]


def test_model_resume_reports_membership_separately_from_interrupted_stream(predictor):
    state = predictor.dispatch("sam_state", {})
    assert state == {"active_ids": [3, 8, 12], "propagated": [1, 3, 8]}
    predictor.dispatch("sam_refine", {"index": 56, "id": 3})
    assert predictor.model.state["action_history"][-1] == {
        "type": "refine",
        "frame_idx": 56,
        "obj_ids": [3],
    }
