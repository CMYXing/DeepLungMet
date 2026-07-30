# Model card

DeepLungMet combines a two-level 3-D FPN detector, a three-model
false-positive reduction ensemble, and a binary classifier for metastatic
versus non-metastatic pulmonary nodules.

Model weights are not included in this source repository. Authorized,
versioned checkpoints may be distributed separately. The v2 checkpoint format
stores metadata as Python basic types and is readable with
`torch.load(..., weights_only=True)`.

## Intended use

The models support research reproducibility in pulmonary nodule detection and
lung-metastasis classification. They are not medical devices and must not be
used as the sole basis for diagnosis, treatment, or patient selection.

## Inputs and outputs

Input is a chest CT volume readable by SimpleITK. A binary lung mask is
optional; the software can instead estimate a coarse search region or search
the whole volume.

For each retained candidate, the model returns physical center coordinates,
box dimensions, detection probability, metastasis probability, and predicted
class. The result schema does not retain the source filename or path.

## Limitations

- Performance can vary with reconstruction method, spacing, orientation,
  field of view, disease pattern, and scanner population.
- The automatic lung region is a search heuristic, not a clinical
  segmentation.
- The release has not been validated for clinical deployment or prospective
  decision-making.
- Hardware backends can produce small numerical differences. CPU is the
  compatibility baseline on macOS when MPS lacks a required operation.
- Users remain responsible for validating the software and model assets in
  their own setting.

Separately distributed weights are licensed under CC BY-NC 4.0; see
`LICENSE-MODELS-DATA`.
