"""Per-image experiment logic. One image embedding is reused for every prompt on that image."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import all_metrics, dice, iou
from .prompts import box_from_mask, first_click, next_click, perturb_boxes, perturb_points


@dataclass
class ExpConfig:
    max_clicks: int = 15
    n_perturb: int = 16
    box_jitter: float = 0.10     # each box edge moves up to +-10% of box side
    point_inner_frac: float = 0.3
    threshold: float = 0.5
    seed: int = 0


def _uncertainty(base: np.ndarray, perturbed: np.ndarray) -> dict:
    """Uncertainty from a stack of binary masks predicted under perturbed prompts.

    unc_iou     : 1 - mean IoU between each perturbed mask and the unperturbed prediction.
    unc_entropy : mean binary entropy of the per-pixel vote, over pixels any mask labels lesion.
    """
    ious = [iou(m, base) for m in perturbed]
    vote = perturbed.mean(axis=0)
    union = perturbed.any(axis=0) | base
    p = np.clip(vote[union], 1e-6, 1 - 1e-6)
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return {"unc_iou": 1.0 - float(np.mean(ious)), "unc_entropy": float(ent.mean()) if ent.size else 0.0}


def run_box(seg, gts: list[np.ndarray], cfg: ExpConfig, rng) -> list[dict]:
    hw = gts[0].shape
    boxes = np.stack([box_from_mask(g) for g in gts])
    probs, scores = seg.predict(boxes=boxes)
    rows = []
    for i, gt in enumerate(gts):
        pred = probs[i] > cfg.threshold
        row = {"pred_iou": float(scores[i]), **all_metrics(pred, gt)}
        pert = perturb_boxes(boxes[i], cfg.n_perturb, cfg.box_jitter, hw, rng)
        pprobs, _ = seg.predict(boxes=pert)
        row.update(_uncertainty(pred, pprobs > cfg.threshold))
        rows.append(row)
    return rows


def run_point(seg, gts: list[np.ndarray], cfg: ExpConfig, rng) -> list[dict]:
    """Single positive click at the lesion centre + perturbed-click uncertainty."""
    rows = []
    for gt in gts:
        pt = np.array([first_click(gt)], np.float32)
        probs, scores = seg.predict(points=pt[None], labels=[[1]], multimask=True)
        pred = probs[0] > cfg.threshold
        row = {"pred_iou": float(scores[0]), **all_metrics(pred, gt)}
        alt = perturb_points(gt, cfg.n_perturb, rng, cfg.point_inner_frac)  # (n, 2)
        pprobs, _ = seg.predict(points=alt[:, None, :], labels=np.ones((len(alt), 1)), multimask=True)
        row.update(_uncertainty(pred, pprobs > cfg.threshold))
        rows.append(row)
    return rows


def run_clicks(seg, gt: np.ndarray, cfg: ExpConfig, with_box: bool) -> list[dict]:
    """Simulated interactive session. Returns one row per number of clicks k.

    with_box=False : clicks only, k = 1..max_clicks (first click = lesion centre).
    with_box=True  : box first (k = 0), then corrective clicks k = 1..max_clicks.
    """
    rows = []
    pts, labs = [], []
    box = box_from_mask(gt)[None] if with_box else None
    if with_box:
        probs, _ = seg.predict(boxes=box)
        pred = probs[0] > cfg.threshold
        rows.append({"k": 0, "dice": dice(pred, gt), "iou": iou(pred, gt)})
    else:
        pts.append(first_click(gt))
        labs.append(1)
        probs, _ = seg.predict(points=np.array(pts, np.float32)[None], labels=[labs], multimask=True)
        pred = probs[0] > cfg.threshold
        rows.append({"k": 1, "dice": dice(pred, gt), "iou": iou(pred, gt)})
    while rows[-1]["k"] < cfg.max_clicks:
        nc = next_click(pred, gt)
        if nc is None:  # perfect mask: carry the score forward
            rows.append({**rows[-1], "k": rows[-1]["k"] + 1})
            continue
        (x, y), lab = nc
        pts.append((x, y))
        labs.append(lab)
        probs, _ = seg.predict(boxes=box, points=np.array(pts, np.float32)[None], labels=[labs], multimask=False)
        pred = probs[0] > cfg.threshold
        rows.append({"k": rows[-1]["k"] + 1, "dice": dice(pred, gt), "iou": iou(pred, gt)})
    return rows
