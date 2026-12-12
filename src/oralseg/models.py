"""SAM / MedSAM wrapper with an embedding cache so many prompts per image only cost the light decoder.

Preprocessing follows each model's original code:
  * SAM    : resize longest side to 1024, ImageNet mean/std normalisation, zero-pad to 1024x1024.
  * MedSAM : resize to 1024x1024 (aspect not preserved), min-max normalise to [0, 1].
  * MedSAM letterbox ("medsam_pad", ablation): same weights and normalisation as MedSAM, but the image
    is resized on its longest side and zero-padded like SAM, so 4000x1800 photos (2.22:1) are not
    squashed 2.2x horizontally. Isolates the effect of the aspect distortion on MedSAM.

An optional colour normalisation (none | grayworld | clahe) can be applied before either pipeline.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .quality import color_normalise

SAM_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
SAM_STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PromptableSegmenter:
    def __init__(self, name: str, device: str = "auto", model_id: str | None = None, color_norm: str = "none"):
        from transformers import SamModel

        self.name = name
        self.style = "medsam" if "medsam" in name else "sam"
        # letterbox = keep the aspect ratio (resize longest side + pad); MedSAM's own code does not
        self.letterbox = self.style == "sam" or name.endswith("_pad")
        self.color_norm = color_norm
        self.device = pick_device(device)
        self.model = SamModel.from_pretrained(model_id or C.MODEL_IDS[name]).to(self.device).eval()
        self.size = 1024
        self._emb = None
        self._hw = None

    # ------------------------------------------------------------------ image
    @torch.no_grad()
    def set_image(self, image: np.ndarray) -> None:
        """image: HxWx3 uint8 RGB."""
        h, w = image.shape[:2]
        self._hw = (h, w)
        image = color_normalise(image, self.color_norm)
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()  # 3,H,W in [0,255]
        if self.letterbox:
            s = self.size / max(h, w)
            nh, nw = int(round(h * s)), int(round(w * s))
            self._resized_hw = (nh, nw)
            mode = "bilinear" if self.style == "sam" else "bicubic"
            x = F.interpolate(x[None], (nh, nw), mode=mode, align_corners=False, antialias=True)[0]
            if self.style == "sam":
                x = (x - SAM_MEAN) / SAM_STD
            else:  # MedSAM normalisation, padding stays 0 (= the darkest value after min-max)
                x = (x - x.min()) / (x.max() - x.min()).clamp(min=1e-8)
            x = F.pad(x, (0, self.size - nw, 0, self.size - nh))
        else:
            x = F.interpolate(x[None], (self.size, self.size), mode="bicubic", align_corners=False, antialias=True)[0]
            x = (x - x.min()) / (x.max() - x.min()).clamp(min=1e-8)
        self._emb = self.model.get_image_embeddings(x[None].to(self.device))

    def _scale_xy(self, xy: np.ndarray) -> np.ndarray:
        """Image pixel coords (..., 2 or 4 as x,y pairs) -> 1024 model space."""
        h, w = self._hw
        xy = np.asarray(xy, dtype=np.float32).copy()
        if self.letterbox:
            s = self.size / max(h, w)
            return xy * s
        sx, sy = self.size / w, self.size / h
        xy[..., 0::2] *= sx
        xy[..., 1::2] *= sy
        return xy

    def _upsample(self, low_res: torch.Tensor) -> torch.Tensor:
        """(N, 256, 256) logits -> (N, H, W) logits at the image resolution."""
        h, w = self._hw
        x = low_res[:, None]
        if self.letterbox:
            x = F.interpolate(x, (self.size, self.size), mode="bilinear", align_corners=False)
            nh, nw = self._resized_hw
            x = x[..., :nh, :nw]
        x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
        return x[:, 0]

    # ------------------------------------------------------------------ prompts
    @torch.no_grad()
    def predict(self, boxes=None, points=None, labels=None, multimask: bool = False):
        """Run the mask decoder for a batch of prompts on the current image.

        boxes : (N, 4) xyxy, or None
        points: (N, K, 2) xy, with labels (N, K) in {0, 1}; or None
        Returns probs (N, H, W) float32 in [0,1] and predicted IoU scores (N,).
        When multimask=True, the mask with the highest predicted IoU is kept for each prompt.
        """
        assert self._emb is not None, "call set_image first"
        kw = {}
        if boxes is not None:
            b = self._scale_xy(np.asarray(boxes, np.float32).reshape(-1, 4))
            kw["input_boxes"] = torch.from_numpy(b)[None].to(self.device)
        if points is not None:
            p = self._scale_xy(np.asarray(points, np.float32))
            if p.ndim == 2:
                p = p[None]
            kw["input_points"] = torch.from_numpy(p)[None].to(self.device)
            lab = np.asarray(labels, np.int64).reshape(p.shape[0], p.shape[1])
            kw["input_labels"] = torch.from_numpy(lab)[None].to(self.device)
        out = self.model(image_embeddings=self._emb, multimask_output=multimask, **kw)
        masks = out.pred_masks[0]      # (N, M, 256, 256)
        scores = out.iou_scores[0]     # (N, M)
        best = scores.argmax(dim=1)
        idx = torch.arange(masks.shape[0], device=masks.device)
        logits = masks[idx, best]      # (N, 256, 256)
        probs = torch.sigmoid(self._upsample(logits.float()))
        return probs.cpu().numpy(), scores[idx, best].float().cpu().numpy()
