# DeepLungMet

DeepLungMet is the inference code accompanying our study of pulmonary nodule
detection and lung-metastasis classification. The pipeline combines:

1. a two-level 3-D FPN detector;
2. a three-model false-positive reduction ensemble;
3. a binary metastasis classifier.

This repository includes the inference source code, six pretrained model
checkpoints, and two example chest CT volumes with a nodule annotation table.
The CT volumes and checkpoints are stored with Git LFS.

## Installation

```bash
git clone https://github.com/CMYXing/DeepLungMet.git
cd DeepLungMet
git lfs pull
conda create -n deep-lung-met python=3.11 pip -y
conda activate deep-lung-met
python -m pip install -e ".[notebook]"
```

Python 3.10–3.12 is supported on Linux and macOS.

## Model assets

The included model bundle has this structure:

```text
models/
  manifest.json
  detection/
    config.ini
    level0.pth
    level1.pth
  false_positive_reduction/
    basic/
      model_bag1_130.pth
      model_bag2_170.pth
      model_bag3_180.pth
  metastasis_classification/
    label_index.csv
    model.pth
```

The command-line interface and notebook use this `models/` directory by
default. You can select another bundle with `--models` or
`DEEPLUNGMET_MODEL_DIR`. The checkpoints are compatible with restricted
PyTorch loading (`weights_only=True`).

## Inference

```bash
deeplungmet \
  --image "$CT_PATH" \
  --models models \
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
dimensions (`width`, `height`, `depth`).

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

## Visualization

The notebook at `examples/end_to_end_inference.ipynb` classifies nodules listed
in a CSV file as metastatic or non-metastatic. It shows each nodule on an axial
slice through its center, labelled with the primary tumor, density type, reference label, and predicted class.

The CSV needs these columns: `image_path`, `x`, `y`, `z`, `width`, `height`,
`Primary tumor`, `density_type`, and `Label`. Coordinates and sizes are in
physical millimetres.

Set `DEEPLUNGMET_MODEL_DIR`, `DEEPLUNGMET_NODULE_CSV`, and `DEEPLUNGMET_IMAGE_ROOT`
to choose the model directory, nodule CSV, and CT directory.

By default the notebook uses the two example cases and
`data/example/nodules.csv`. Run `git lfs pull` after cloning if the CT volumes
or checkpoints appear as small pointer files.

## Repository contents

```text
DeepLungMet/    inference package
data/example/   two de-identified example cases and nodule CSV
examples/       nodule visualization notebook
models/         pretrained inference checkpoints and configuration
```

Source code is licensed under Apache-2.0. The included model weights and
example data use CC BY-NC 4.0; see `LICENSE-MODELS-DATA`.

DeepLungMet is research software, not a medical device, and must not be used as
the sole basis for diagnosis or treatment.
