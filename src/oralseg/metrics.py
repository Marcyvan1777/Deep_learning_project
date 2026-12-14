"""Overlap and boundary metrics for binary masks."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(p, g).sum() / s


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    u = np.logical_or(p, g).sum()
    return 1.0 if u == 0 else np.logical_and(p, g).sum() / u


def _boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def _dist_to(boundary: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest boundary pixel."""
    return ndimage.distance_transform_edt(~boundary)


def boundary_metrics(pred: np.ndarray, gt: np.ndarray, tol_px: float) -> dict:
    """HD95 (px) and Normalised Surface Dice at tolerance tol_px."""
    bp, bg = _boundary(pred), _boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        both_empty = bp.sum() == 0 and bg.sum() == 0
        return {"hd95": 0.0 if both_empty else np.nan, "nsd": 1.0 if both_empty else 0.0}
    d_p2g = _dist_to(bg)[bp]
    d_g2p = _dist_to(bp)[bg]
    hd95 = float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))
    nsd = float(((d_p2g <= tol_px).sum() + (d_g2p <= tol_px).sum()) / (len(d_p2g) + len(d_g2p)))
    return {"hd95": hd95, "nsd": nsd}


def all_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    h, w = gt.shape
    diag = float(np.hypot(h, w))
    tol = 0.01 * diag  # NSD tolerance = 1% of image diagonal (~13 px at 1024)
    bm = boundary_metrics(pred, gt, tol)
    return {
        "dice": dice(pred, gt),
        "iou": iou(pred, gt),
        "hd95": bm["hd95"],
        "hd95_norm": bm["hd95"] / diag if np.isfinite(bm["hd95"]) else np.nan,
        "nsd": bm["nsd"],
    }
