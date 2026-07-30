"""Notebook-friendly visualization of pipeline predictions."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import SimpleITK as sitk


def show_predictions(
    image_path,
    results,
    *,
    max_nodules: int = 6,
    window=(-1000.0, 400.0),
    box_scale: float = 2.0,
):
    if box_scale <= 0:
        raise ValueError("box_scale must be positive")

    image = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    array = sitk.GetArrayFromImage(image)
    selected = sorted(
        results,
        key=lambda item: float(item["detection_probability"]),
        reverse=True,
    )[:max_nodules]
    if not selected:
        figure, axis = plt.subplots(figsize=(7, 7))
        axis.imshow(array[array.shape[0] // 2], cmap="gray", vmin=window[0], vmax=window[1])
        axis.set_title("No candidates passed the configured thresholds")
        axis.axis("off")
        return figure

    columns = min(3, len(selected))
    rows = math.ceil(len(selected) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, result in zip(axes, selected):
        center = image.TransformPhysicalPointToContinuousIndex(
            tuple(float(result[key]) for key in ("x", "y", "z"))
        )
        size = np.asarray(
            tuple(float(result[key]) for key in ("width", "height", "depth")),
            dtype=np.float64,
        ) / np.asarray(image.GetSpacing(), dtype=np.float64) * box_scale
        z_index = int(np.clip(round(center[2]), 0, array.shape[0] - 1))
        axis.imshow(array[z_index], cmap="gray", vmin=window[0], vmax=window[1])
        color = "tab:red" if result["predicted_class"] == "metastatic" else "tab:cyan"
        axis.add_patch(
            Rectangle(
                (center[0] - size[0] / 2.0, center[1] - size[1] / 2.0),
                size[0],
                size[1],
                fill=False,
                edgecolor=color,
                linewidth=2,
            )
        )
        axis.set_title(
            f"{result['predicted_class']}\n"
            f"det={float(result['detection_probability']):.3f}, "
            f"met={float(result['metastatic_probability']):.3f}"
        )
        axis.axis("off")
    for axis in axes[len(selected) :]:
        axis.axis("off")
    figure.tight_layout()
    return figure
