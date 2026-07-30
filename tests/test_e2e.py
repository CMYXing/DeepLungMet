import os

import pytest

from DeepLungMet import DeepLungMetPipeline


@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("DEEPLUNGMET_RUN_E2E") != "1",
    reason="full-volume inference requires explicit opt-in",
)
def test_case_0001_end_to_end():
    image = os.environ.get("DEEPLUNGMET_TEST_IMAGE")
    model_root = os.environ.get("DEEPLUNGMET_MODEL_DIR")
    if not image or not model_root:
        pytest.skip(
            "set DEEPLUNGMET_TEST_IMAGE and DEEPLUNGMET_MODEL_DIR "
            "to run the asset-dependent test"
        )
    pipeline = DeepLungMetPipeline(
        model_root=model_root,
        device="auto",
        num_threads=2,
    )
    results = pipeline.predict(image, mask_mode="auto", verbose=False)
    assert isinstance(results, list)
    for result in results:
        assert "image_path" not in result
        assert 0.0 <= result["detection_probability"] <= 1.0
        assert 0.0 <= result["metastatic_probability"] <= 1.0
        assert result["predicted_class"] in {"metastatic", "non_metastatic"}
