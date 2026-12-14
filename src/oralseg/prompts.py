"""Prompt simulation: boxes from masks, interactive click simulation, prompt perturbation."""
from __future__ import annotations

import cv2
import numpy as np


def box_from_mask(mask: np.ndarray) -> np.ndarray:
    """Tight [x0, y0, x1, y1] box (pixel coords, inclusive -> exclusive on the right)."""
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def _interior_point(region: np.ndarray) -> tuple[tuple[int, int], float]:
    """Point of a region furthest from its border (x, y) and that distance."""
    padded = np.pad(region.astype(np.uint8), 1)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return (int(x), int(y)), float(dt[y, x])


def first_click(gt: np.ndarray) -> tuple[int, int]:
    """Positive click at the most interior point of the lesion (standard NoC protocol)."""
    return _interior_point(gt)[0]


def next_click(pred: np.ndarray, gt: np.ndarray) -> tuple[tuple[int, int], int] | None:
    """Corrective click at the centre of the largest error region.

    Returns ((x, y), label) with label 1 for a missed lesion area (false negative)
    and 0 for a wrongly included area (false positive), or None if the mask is perfect.
    """
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(pred, ~gt)
    if not fn.any() and not fp.any():
        return None
    (pfn, dfn) = _interior_point(fn) if fn.any() else ((0, 0), -1.0)
    (pfp, dfp) = _interior_point(fp) if fp.any() else ((0, 0), -1.0)
    return (pfn, 1) if dfn >= dfp else (pfp, 0)


# ----------------------------------------------------------------------------- perturbations
def perturb_boxes(box: np.ndarray, n: int, scale: float, img_hw: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """n jittered copies of a box: each edge moves by U(-scale, scale) * box side length.

    Simulates the imprecision of a real annotator drawing a box.
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    jit = rng.uniform(-scale, scale, size=(n, 4)) * np.array([w, h, w, h])
    out = box[None, :] + jit
    H, W = img_hw
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, W)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, H)
    # keep boxes valid (x1 > x0 + 1, y1 > y0 + 1)
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 2)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 2)
    return out.astype(np.float32)


def perturb_points(gt: np.ndarray, n: int, rng: np.random.Generator, inner_frac: float = 0.3) -> np.ndarray:
    """n alternative single positive clicks sampled inside the lesion's inner region.

    The inner region = pixels at least `inner_frac` x max-depth away from the lesion border,
    i.e. clicks a plausible annotator might place "somewhere in the middle".
    """
    padded = np.pad(gt.astype(np.uint8), 1)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(dt >= inner_frac * dt.max())
    idx = rng.choice(len(xs), size=n, replace=len(xs) < n)
    return np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)
