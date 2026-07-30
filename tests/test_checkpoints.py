from pathlib import Path

import pytest

from DeepLungMet.checkpoints import load_checkpoint
from DeepLungMet.paths import default_model_root


CHECKPOINTS = (
    "detection/level0.pth",
    "detection/level1.pth",
    "false_positive_reduction/basic/model_bag1_130.pth",
    "false_positive_reduction/basic/model_bag2_170.pth",
    "false_positive_reduction/basic/model_bag3_180.pth",
    "metastasis_classification/model.pth",
)


@pytest.mark.parametrize("relative_path", CHECKPOINTS)
def test_checkpoint_supports_restricted_loading(relative_path):
    path = default_model_root() / relative_path
    if not path.is_file():
        pytest.skip("model assets are distributed separately")
    checkpoint = load_checkpoint(path)
    state_dict = checkpoint.get("state_dict")
    assert isinstance(state_dict, dict)
    assert state_dict
    assert all(isinstance(name, str) for name in state_dict)
    assert all(hasattr(tensor, "shape") for tensor in state_dict.values())


def test_release_checkpoint_list_has_no_absolute_paths():
    assert all(not Path(path).is_absolute() for path in CHECKPOINTS)
