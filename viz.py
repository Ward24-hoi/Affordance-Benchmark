"""Visualisatie- en laadhulpjes (ongewijzigd overgenomen uit de oude app.py)."""

import gradio as gr
import numpy as np
from PIL import Image

# UMD-kleuren van aff-seg (RGB).
# 1 grasp, 2 cut, 3 scoop, 4 contain, 5 pound, 6 support, 7 wrap-grasp
PALETTE = {
    1: (255, 0, 0),
    2: (0, 0, 255),
    3: (255, 255, 0),
    4: (0, 255, 0),
    5: (128, 80, 215),
    6: (0, 255, 255),
    7: (205, 127, 50),
}

FALLBACK_COLOR = (200, 200, 200)


def pct(value):

    if value is None:
        return None

    return round(100.0 * float(value), 2)


def jet(x):

    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)

    return np.stack([r, g, b], axis=-1)


def colorize(class_mask):
    """Klasse-ID-masker (H, W) -> RGB met het aff-seg-palet; 0 = zwart."""

    out = np.zeros((*class_mask.shape, 3), dtype=np.uint8)

    for class_id in np.unique(class_mask):

        if class_id > 0:

            out[class_mask == class_id] = PALETTE.get(
                int(class_id),
                FALLBACK_COLOR,
            )

    return out


def make_overlay(image, result):

    base = image.convert("RGB")
    width, height = base.size
    base_array = np.asarray(base).astype(np.float32)

    heat = result.get("heat")
    class_mask = result.get("class_mask")

    if heat is not None:

        heat_image = Image.fromarray(
            (heat * 255).clip(0, 255).astype(np.uint8)
        ).resize((width, height), Image.BICUBIC)

        heat_array = np.asarray(heat_image).astype(np.float32) / 255.0

        color = jet(heat_array) * 255.0
        alpha = (0.65 * heat_array)[..., None]
        kind = "heatmap"

    elif class_mask is not None and class_mask.shape == (height, width):

        color = colorize(class_mask).astype(np.float32)
        alpha = (0.5 * (class_mask > 0).astype(np.float32))[..., None]
        kind = "klassen"

    else:

        mask_image = Image.fromarray(
            (result["mask"] * 255).astype(np.uint8)
        ).resize((width, height), Image.NEAREST)

        mask = (np.asarray(mask_image) > 0).astype(np.float32)

        color = np.zeros_like(base_array)
        color[..., 0] = 255.0
        color[..., 1] = 40.0
        color[..., 2] = 40.0

        alpha = (0.5 * mask)[..., None]
        kind = "masker"

    output = base_array * (1 - alpha) + color * alpha

    return Image.fromarray(output.clip(0, 255).astype(np.uint8)), kind


def _path_of(file):

    path = file if isinstance(file, str) else getattr(file, "name", None)

    if path is None:
        raise gr.Error("Kan ground-truthbestand niet openen.")

    return path


def load_gt(gt_file):
    """PNG met klasse-ID's als pixelwaarden -> uint8-array."""

    if gt_file is None:
        return None

    image = Image.open(_path_of(gt_file))

    if image.mode not in ("L", "P", "I", "I;16"):
        raise gr.Error(
            "Ground truth moet een PNG zijn met "
            "klasse-ID's als pixelwaarden."
        )

    return np.asarray(image).astype(np.uint8)


def load_gray(gt_file):
    """Grijswaarden-PNG (heatmap of binair masker) -> float 0..1."""

    if gt_file is None:
        return None

    image = Image.open(_path_of(gt_file)).convert("L")

    return np.asarray(image).astype(np.float32) / 255.0