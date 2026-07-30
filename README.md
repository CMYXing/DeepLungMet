# DeepLungMet

DeepLungMet is the inference code accompanying our study of pulmonary nodule
detection and lung-metastasis classification. The pipeline combines:

1. a two-level 3-D FPN detector;
2. a three-model false-positive reduction ensemble;
3. a binary metastasis classifier.

This repository is the source-code release. It does not contain CT volumes,
patient data, annotations, or model weights. Versioned model and example-data
archives may be distributed separately under their own license.

## Installation

```bash
git clone <repository-url>
cd DeepLungMet
conda create -n deep-lung-met python=3.11 pip -y
conda activate deep-lung-met
python -m pip install -e ".[notebook,test]"
```

Python 3.10–3.12 is supported on Linux and macOS. `--device auto` selects CUDA
when available, then a compatible Apple MPS backend, and otherwise CPU.

## Model assets

Place an authorized model bundle in a directory with this structure:

```text
models/
  detection/
    config.ini
    level0.pth
    level1.pth
  false_positive_reduction/
    basic/
      config.ini
      model_bag1_130.pth
      model_bag2_170.pth
      model_bag3_180.pth
  metastasis_classification/
    label_index.csv
    model.pth
```

Pass that directory with `--models` or set `DEEPLUNGMET_MODEL_DIR` in the
notebook. Checkpoints supplied for this release are compatible with restricted
PyTorch loading (`weights_only=True`).

## Inference

```bash
deeplungmet \
  --image "$CT_PATH" \
  --models "$DEEPLUNGMET_MODEL_DIR" \
  --mask-mode auto \
  --device auto \
  --threads 4 \
  --output output/predictions.csv
```

An external binary lung mask can be supplied with `--lung-mask` and
`--mask-mode provided`. Use `--mask-mode none` to search the whole volume.
The automatic mask is a coarse search-region estimate, not a validated lung
segmentation.

The output CSV contains detection probability, metastasis probability,
predicted class, physical center coordinates (`x`, `y`, `z`), and box
dimensions (`width`, `height`, `depth`). It intentionally omits the input
filename and path.

The same workflow is available from Python:

```python
import os

from DeepLungMet import DeepLungMetPipeline

pipeline = DeepLungMetPipeline(
    model_root=os.environ["DEEPLUNGMET_MODEL_DIR"],
    device="auto",
    num_threads=4,
)
results = pipeline.predict(os.environ["DEEPLUNGMET_CT_PATH"], mask_mode="auto")
```

The clean notebook at `examples/end_to_end_inference.ipynb` reads the model,
image, and output locations from environment variables. It contains no
executed output or embedded CT image.

## Tests

The default suite is lightweight; tests that require separately distributed
model assets are skipped when those files are absent:

```bash
pytest -m "not e2e"
```

Full-volume inference is opt-in because it can run for a long time:

```bash
DEEPLUNGMET_RUN_E2E=1 \
DEEPLUNGMET_MODEL_DIR="$MODEL_DIR" \
DEEPLUNGMET_TEST_IMAGE="$CT_PATH" \
pytest -m e2e -s
```

## Repository contents

```text
DeepLungMet/    inference package
examples/       clean notebook
tests/          unit and optional end-to-end tests
```

Source code is licensed under Apache-2.0. Separately distributed model weights
and example data use CC BY-NC 4.0; see `LICENSE-MODELS-DATA`.

DeepLungMet is research software, not a medical device, and must not be used as
the sole basis for diagnosis or treatment. See `MODEL_CARD.md` and
`DATA_CARD.md` for further limitations.
