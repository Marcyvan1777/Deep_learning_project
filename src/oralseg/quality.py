"""Image-quality features, lesion geometry/contrast descriptors and optional colour normalisation.

These are used for the data analysis (what the images and lesions look like) and for the failure
analysis (which of these properties explain a low Dice).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .data import open_image_safe

EXIF_ORIENTATION, EXIF_MAKE, EXIF_MODEL = 0x0112, 0x010F, 0x0110

# Flags used in the analysis. Thresholds come from the distribution over the 3,000 images
# (Laplacian variance computed on a 512 px greyscale thumbnail).
BLUR_SEVERE = 25.0     # ~8% of images: visibly out of focus
BLUR_SOFT = 50.0       # ~26% of images: soft
DARK = 70.0            # whole-frame mean grey level (fallback when there is no cavity mask)
CAV_DARK = 75.0        # mean grey level inside the annotated oral cavity (~2% of images)


# ----------------------------------------------------------------------------- whole image
def image_quality(path: Path, thumb: int = 512) -> dict:
    """Metadata and quality features of one raw image (EXIF-corrected for the pixel statistics)."""
    im, truncated = open_image_safe(path)
    exif = im.getexif()
    w, h = im.size
    a = np.asarray(_thumb(ImageOps.exif_transpose(im).convert("RGB"), thumb))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    r, gg, b = (a[..., i].mean() for i in range(3))
    stem = Path(path).stem.split("-")
    return {
        "file_name": Path(path).name,
        "prefix": stem[0],
        "truncated": truncated,
        "camera_make": str(exif.get(EXIF_MAKE, "")).strip("\x00 ") or "unknown",
        "camera_model": str(exif.get(EXIF_MODEL, "")).strip("\x00 ") or "unknown",
        "exif_orientation": int(exif.get(EXIF_ORIENTATION, 1) or 1),
        "raw_w": w, "raw_h": h,
        "aspect": round(max(w, h) / min(w, h), 2),
        "file_kb": Path(path).stat().st_size // 1024,
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
        "blur_lapvar": float(cv2.Laplacian(g, cv2.CV_64F).var()),  # low = blurry
        "saturation": float(hsv[..., 1].mean()),
        "mean_r": float(r), "mean_g": float(gg), "mean_b": float(b),
        "cast_rg": float(r / max(gg, 1e-6)),  # warm/orange cast when high
        "clip_dark": float((g < 5).mean()),
        "clip_bright": float((g > 250).mean()),
    }


def quality_flags(df):
    """Add boolean flags and a single 'quality' label to a DataFrame of image_quality() rows.

    If the cavity columns from region_quality() are present (cav_brightness, cav_blur), darkness and
    blur are judged INSIDE THE MOUTH. Whole-frame values are dominated by the black background and
    the skin around the mouth: on the real data they flagged frontal smile photos of patients with
    darker skin as 'dark' and 'blurry' although the mouth itself was well lit and sharp.
    """
    df = df.copy()
    has_cav = "cav_brightness" in df and df["cav_brightness"].notna().any()
    blur = df["cav_blur"].fillna(df["blur_lapvar"]) if has_cav else df["blur_lapvar"]
    bright = df["cav_brightness"].fillna(df["brightness"]) if has_cav else df["brightness"]
    dark_thr = CAV_DARK if has_cav else DARK
    df["is_blurry"] = blur < BLUR_SEVERE
    df["is_soft"] = blur < BLUR_SOFT
    df["is_dark"] = bright < dark_thr
    df["is_wide"] = df["aspect"] > 1.5
    df["quality"] = np.where(df["is_blurry"] | df["is_dark"], "poor", np.where(df["is_soft"], "soft", "good"))
    df["poor_reason"] = np.select([df["is_blurry"] & df["is_dark"], df["is_blurry"], df["is_dark"]],
                                  ["blurry+dark", "blurry", "dark"], "")
    df["quality_basis"] = "cavity" if has_cav else "whole frame"
    return df


def region_quality(image: np.ndarray, mask: np.ndarray, thumb: int = 512, erode_px: int = 5) -> dict:
    """Brightness, sharpness and colour cast inside a region (the annotated oral cavity).

    The image is first reduced to `thumb` px on the long side so cav_blur is on the same scale as
    the whole-frame blur_lapvar. The mask is eroded so the strong lip/teeth border does not count
    as 'sharpness' of the region.
    """
    h, w = mask.shape
    s = thumb / max(h, w)
    if s < 1:
        size = (max(1, round(w * s)), max(1, round(h * s)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    m = mask.astype(bool)
    if m.sum() < 50:
        return {"cav_frac": float(m.mean()), "cav_brightness": np.nan, "cav_blur": np.nan, "cav_cast_rg": np.nan}
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    inner = cv2.erode(m.astype(np.uint8), k) > 0
    inner = inner if inner.sum() >= 50 else m
    r, gg = image[..., 0][m].mean(), image[..., 1][m].mean()
    return {
        "cav_frac": float(m.mean()),
        "cav_brightness": float(g[m].mean()),
        "cav_blur": float(lap[inner].var()),
        "cav_cast_rg": float(r / max(gg, 1e-6)),
    }


def _thumb(im: Image.Image, size: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((size, size))
    return im


# ----------------------------------------------------------------------------- lesion descriptors
def lesion_geometry(mask: np.ndarray) -> dict:
    """Shape descriptors of one binary lesion mask (working resolution).

    box_fill   : mask area / tight box area. Low -> the box prompt is mostly background.
    solidity   : mask area / convex hull area. Low -> irregular, concave outline.
    n_components: separate pieces in one instance (fragmented lesions are hard for one prompt).
    elongation : major / minor axis of the fitted ellipse.
    touches_border: lesion cut by the photo frame.
    """
    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    area = len(xs)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    n_comp = cv2.connectedComponents(m)[0] - 1
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Hull rasterised and counted in pixels, like the mask itself (contourArea on pixel centres
    # underestimates the hull by half a pixel along the border, giving solidity > 1).
    hull_area = 0
    if cnts:
        hull_img = np.zeros_like(m)
        cv2.fillConvexPoly(hull_img, cv2.convexHull(np.vstack(cnts)), 1)
        hull_area = int(hull_img.sum())
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    cov = np.cov(np.stack([xs, ys])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))
    H, W = m.shape
    return {
        "box_fill": area / (bw * bh),
        "solidity": area / hull_area if hull_area > 0 else np.nan,
        "n_components": n_comp,
        "elongation": float(np.sqrt(ev[1] / max(ev[0], 1e-6))),
        "compactness": 4 * np.pi * area / perim ** 2 if perim > 0 else np.nan,  # 1 = circle
        "touches_border": bool(xs.min() == 0 or ys.min() == 0 or xs.max() == W - 1 or ys.max() == H - 1),
        "cx_rel": xs.mean() / W, "cy_rel": ys.mean() / H,
        "box_w": int(bw), "box_h": int(bh),
    }


def lesion_contrast(image: np.ndarray, mask: np.ndarray, ring_px: int = 15) -> dict:
    """How different the lesion looks from the tissue right around it.

    delta_e     : CIE76 colour difference (Lab) between mean lesion colour and a ring of
                  `ring_px` pixels outside the lesion. < ~10 is a subtle, low-contrast lesion.
    edge_grad   : mean gradient magnitude on the lesion contour (sharp vs diffuse border).
    """
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    ring = (cv2.dilate(m, k) > 0) & (m == 0)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255  # OpenCV 8-bit Lab -> L in [0,100], a/b offset by 128
    lab[..., 1:] -= 128
    if ring.sum() == 0:
        return {"delta_e": np.nan, "delta_L": np.nan, "edge_grad": np.nan}
    li, ri = lab[m > 0].mean(0), lab[ring].mean(0)
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    edge = (cv2.dilate(m, np.ones((3, 3), np.uint8)) - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    return {
        "delta_e": float(np.linalg.norm(li - ri)),
        "delta_L": float(li[0] - ri[0]),  # > 0: lesion lighter than surroundings (white patch)
        "edge_grad": float(grad[edge].mean()) if edge.any() else np.nan,
    }


# ----------------------------------------------------------------------------- colour normalisation
def color_normalise(image: np.ndarray, method: str = "none") -> np.ndarray:
    """Optional ablation, applied before the model's own preprocessing.

    grayworld: robust white balance (removes the orange cast of warm lighting). Plain gray-world
               (equal channel means over the whole frame) failed on the real photos: frames
               dominated by skin and black background got a strong blue boost (blue teeth/lips).
               See _robust_grayworld.
    clahe    : contrast-limited histogram equalisation on the L channel (brightens dark photos
               without changing hue).
    """
    if method in (None, "", "none"):
        return image
    if method == "grayworld":
        return _robust_grayworld(image)
    if method == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    raise ValueError(f"unknown colour normalisation {method!r}")


def _robust_grayworld(image: np.ndarray, p: int = 6, lo: int = 40, hi: int = 235,
                      gain_range: tuple[float, float] = (0.8, 1.25)) -> np.ndarray:
    """'Shades of grey' white balance (Minkowski p-norm instead of the mean) estimated only on
    mid-tone pixels (ignores the black background and clipped highlights), with per-channel
    gains limited to `gain_range` so a skin-dominated frame cannot be pushed to blue."""
    x = image.astype(np.float32)
    L = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sel = (L > lo) & (L < hi)
    px = x[sel] if sel.sum() > 500 else x.reshape(-1, 3)
    m = np.power(np.power(px, p).mean(0), 1 / p)
    gains = np.clip(m.mean() / np.maximum(m, 1e-6), *gain_range)
    return np.clip(x * gains, 0, 255).astype(np.uint8)
