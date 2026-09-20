# DeepLungMet model bundle

This directory contains the six PyTorch checkpoints required for DeepLungMet
inference, together with the detector configuration, class mapping, and
`manifest.json`.

- `detection/`: two FPN cascade checkpoints and detector configuration.
- `false_positive_reduction/basic/`: three BasicNet ensemble checkpoints.
- `metastasis_classification/`: BResidualNet checkpoint and class mapping.

All `.pth` files are CPU-portable PyTorch checkpoints and can be read with
restricted loading (`torch.load(..., weights_only=True)`). Keep this directory
intact and pass its path to `deeplungmet --models`.

This bundle contains no CT volumes, annotations, patient mappings, or
inference outputs. The weights are licensed under CC BY-NC 4.0; see the
included `LICENSE-MODELS-DATA` file.
