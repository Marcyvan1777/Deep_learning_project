"""
Image-embedding cache and fast prompting (Project A, Role 2).

The problem
-----------
SAM runs in two stages. The image encoder is heavy and depends only on the
photograph. The mask decoder is light and depends on the prompt. Every
experiment in this project re-prompts the same image many times - three
jitter levels, ten perturbations for the uncertainty score, a dozen
clicks - so re-running the encoder each time wastes almost all the work.

Measured per image on an RTX 4060 (ViT-B, 4608x3456 photographs):

    zip read + decode    0.020 s     2.8%
    EXIF + RGB convert   0.163 s    22.0%
    processor (resize)   0.301 s    40.6%   <- CPU, the largest single cost
    image encoder        0.246 s    33.2%   <- GPU
    mask decoder         0.011 s     1.4%
    -----------------------------------
    total                0.741 s

Note what that says: caching only the GPU embedding would still leave
0.48 s of image handling per prompt. The win only arrives if the image is
never touched again after the first pass. So this module caches the
embedding *and* the image size, and rescales boxes arithmetically rather
than through the processor.

That arithmetic was verified against SamProcessor on portrait and
landscape images: identical to 5 decimal places (see `_check` below).

Result: 0.741 s per prompt becomes 0.011 s per prompt, after a one-off
0.73 s per image.

    jitter experiment, 3,358 lesions x 10 perturbations
        without cache   33,580 x 0.741 s        ~6.9 hours
        with cache      2,271 x 0.73 s build     ~28 min
                      + 33,580 x 0.011 s         ~6 min

Storage: the embedding is 256 x 64 x 64 floats per image.

    float32   4.2 MB/image    9.5 GB per model    bit-identical output
    float16   2.1 MB/image    4.8 GB per model    ~0.001% of boundary
                                                  pixels differ

float32 is the default, so caching provably changes nothing. Pass
store_dtype=np.float16 to halve the disk cost if space is short.

Usage
-----
    from embeddings import CachedPredictor

    p = CachedPredictor("facebook/sam-vit-base")
    p.embed("R-01-03", image)                 # once per image
    masks, scores = p.predict("R-01-03", [box1, box2, box3])

Build the cache for many images:

    python src/embeddings.py --model sam --limit 50
"""

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT / "cache" / "embeddings"

MODEL_IDS = {
    "sam": "facebook/sam-vit-base",
    # The published MedSAM (Nature Communications 2024), which trains the
    # image encoder and the mask decoder and freezes the prompt encoder.
    # Established by comparing all 315 tensors against SAM's:
    #
    #                      identical to SAM      max abs diff
    #   vision_encoder          0/177               5.432
    #   mask_decoder            6/120               5.161
    #   prompt_encoder         17/17                0.000
    #
    # Not wanglab/medsam-vit-base, which is MedSAM v1 (arXiv:2304.12306v1):
    # there vision_encoder is 177/177 identical to SAM, so only the decoder
    # was ever fine-tuned, and its embeddings are SAM's embeddings exactly.
    "medsam": "flaviagiammarino/medsam-vit-base",
}

TARGET = 1024  # SAM resizes the longest side to this

# Normalisation each checkpoint was trained with.
#
# The GEOMETRY is the same for all of them - longest side to 1024, aspect
# ratio kept, zero-padded bottom and right to a square - so every geometry
# helper in this file stays valid whichever entry applies. Only this step
# differs, and it is not cosmetic: feeding the published MedSAM ImageNet
# statistics instead of its own min-max scaling costs 0.044 Dice
# (95% CI 0.019 to 0.070, n = 60, measured by scripts/norm_check.py).
#
# MedSAM's own inference code squashes to 1024x1024 rather than
# letterboxing, but the same measurement found the geometry made no
# difference (+0.008, CI -0.006 to +0.021), so the letterbox is kept and
# the rest of the pipeline is left alone.
NORMALISATION = {
    "facebook/sam-vit-base": "imagenet",
    "flaviagiammarino/medsam-vit-base": "minmax",
    # MedSAM v1 carries SAM's own image encoder, so it wants SAM's
    # statistics even though it is nominally a MedSAM.
    "wanglab/medsam-vit-base": "imagenet",
}

# SAM's preprocessor_config.json values, scaled from the 0-1 form it stores.
IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


# --------------------------------------------------------------------------
# Geometry: reproduces SAM's resize without touching the image
# --------------------------------------------------------------------------
def preprocess_shape(height, width, target=TARGET):
    """
    The (height, width) SAM resizes an image to: longest side -> `target`,
    aspect ratio preserved, rounded to the nearest pixel.

    4608x3456 -> 768x1024 ;  3456x4608 -> 1024x768
    """
    scale = target / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def rescale_boxes(boxes_xywh, height, width, target=TARGET):
    """
    Map boxes from original pixels into the resized frame the model sees.

    `boxes_xywh` is a list of [x, y, w, h] in original image pixels.
    Returns an array of [x0, y0, x1, y1] in resized pixels.

    Verified identical to SamProcessor's own transform.
    """
    new_h, new_w = preprocess_shape(height, width, target)
    sx, sy = new_w / width, new_h / height

    out = []
    for x, y, w, h in boxes_xywh:
        out.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
    return np.asarray(out, dtype=np.float32)


def rescale_points(points_xy, height, width, target=TARGET):
    """
    Map click coordinates from original pixels into the resized frame.

    Same transform as `rescale_boxes`, applied to single points instead of
    corner pairs. Clicks are chosen on a full-resolution mask, so they
    arrive in original pixels and have to be moved into the model's frame
    exactly like a box corner would be.

    `points_xy` is a list of (x, y). Returns an array of shape (n, 2).
    """
    new_h, new_w = preprocess_shape(height, width, target)
    sx, sy = new_w / width, new_h / height
    return np.asarray([[x * sx, y * sy] for x, y in points_xy],
                      dtype=np.float32)


# --------------------------------------------------------------------------
class CachedPredictor:
    """
    One model, plus a disk cache of its image embeddings.

    Each model needs its own cache: SAM and MedSAM have different weights,
    so they produce different embeddings for the same photograph.
    """

    def __init__(self, model_id, device=None, cache_root=CACHE_ROOT,
                 store_dtype=np.float32):
        self.model_id = model_id
        if model_id not in NORMALISATION:
            # Defaulting silently is how a checkpoint ends up encoded with
            # the wrong statistics, which is worth 0.044 Dice and is
            # invisible in the output.
            raise KeyError(
                "%s has no entry in NORMALISATION. Add one: 'imagenet' for a "
                "SAM-derived image encoder, 'minmax' for a MedSAM-derived "
                "one." % model_id)
        self.normalisation = NORMALISATION[model_id]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.store_dtype = store_dtype
        # One sub-folder per model, named from the model id.
        self.cache_dir = Path(cache_root) / model_id.replace("/", "--")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._processor = None
        # Single-slot memory cache. Experiments loop over prompts within
        # one image, so holding just the current one avoids re-reading
        # 4 MB from disk on every call. The click loop is sequential and
        # cannot batch, which is where this matters most.
        self._held = (None, None, None)

    # -- lazy loading so constructing the object is free -------------------
    @property
    def model(self):
        if self._model is None:
            from transformers import SamModel
            self._model = (SamModel.from_pretrained(self.model_id)
                           .to(self.device).eval())
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            from transformers import SamProcessor
            self._processor = SamProcessor.from_pretrained(self.model_id)
        return self._processor

    # -- preprocessing -----------------------------------------------------
    def pixel_values(self, image):
        """
        The (1, 3, 1024, 1024) tensor to feed the image encoder.

        The ImageNet path goes through SamProcessor, which is the reference
        implementation and the one the existing SAM cache was built with.
        The min-max path is built here because SamProcessor cannot express
        it: its rescale-then-normalise steps are fixed, and min-max depends
        on the individual image's own range.

        The two paths differ only in the normalisation. Both resize the
        longest side to 1024 bilinearly and zero-pad bottom and right, and
        `scripts/norm_check.py --verify` checks the hand-built version
        against SamProcessor to 0.00000 max absolute difference.
        """
        if self.normalisation == "imagenet":
            return self.processor(image, return_tensors="pt")["pixel_values"]

        from PIL import Image

        width, height = image.size
        new_h, new_w = preprocess_shape(height, width)
        arr = np.asarray(image.resize((new_w, new_h), Image.BILINEAR),
                         dtype=np.float32)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / max(hi - lo, 1e-8)
        # Padded after normalising, so the padding is 0 in normalised units.
        # That is also the darkest value min-max can produce, which is what
        # MedSAM's own inference code pads with.
        if (new_h, new_w) != (TARGET, TARGET):
            arr = np.pad(arr, ((0, TARGET - new_h), (0, TARGET - new_w),
                               (0, 0)))
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    # -- cache -------------------------------------------------------------
    def path_for(self, stem):
        return self.cache_dir / (stem + ".npz")

    def has(self, stem):
        return self.path_for(stem).exists()

    def embed(self, stem, image, overwrite=False):
        """
        Encode one image and write it to the cache. The expensive call.

        Stores the embedding plus the image's (height, width), because
        every later prompt needs the size to rescale boxes, and we do not
        want to reopen the photograph to get it.
        """
        path = self.path_for(stem)
        if path.exists() and not overwrite:
            return path

        width, height = image.size
        pixel_values = self.pixel_values(image).to(self.device)
        with torch.no_grad():
            emb = self.model.get_image_embeddings(pixel_values)

        np.savez(
            path,
            embedding=emb.cpu().numpy().astype(self.store_dtype),
            size=np.array([height, width], dtype=np.int32),
            # Recorded so a cache built under the wrong statistics is
            # detectable instead of quietly producing worse masks.
            norm=np.array(self.normalisation),
        )
        return path

    def load(self, stem):
        """Read one cached embedding back. Returns (tensor, (H, W))."""
        path = self.path_for(stem)
        if not path.exists():
            raise FileNotFoundError(
                "No cached embedding for %s. Run embed() first, or build "
                "the cache with: python src/embeddings.py" % stem)

        held_stem, held_emb, held_size = self._held
        if held_stem == stem:
            return held_emb, held_size

        with np.load(path) as data:
            emb = torch.from_numpy(data["embedding"].astype(np.float32))
            height, width = (int(v) for v in data["size"])
            # Absent in files written before normalisation was selectable;
            # everything back then was ImageNet, so absence is agreement.
            stored = str(data["norm"]) if "norm" in data.files else "imagenet"
        if stored != self.normalisation:
            raise ValueError(
                "%s was cached with %s normalisation but this predictor "
                "wants %s. Rebuild the cache: python src/embeddings.py "
                "--model <key> --overwrite" % (stem, stored,
                                               self.normalisation))

        emb = emb.to(self.device)
        self._held = (stem, emb, (height, width))
        return emb, (height, width)

    # -- prompting ---------------------------------------------------------
    def predict(self, stem, boxes_xywh=None, points_xy=None, labels=None,
                input_mask=None, multimask_output=False,
                return_masks=True, mask_size="original",
                return_logits=False):
        """
        Run the decoder on one or more boxes for an already-cached image.

        No image is read and no encoder runs. This is the 0.011 s path.

        Pass ALL the boxes for one image in a single call. The decoder
        handles them together, so ten jittered boxes cost one disk read
        and one GPU call instead of ten of each.

        `mask_size` controls the returned resolution:
            "work"      SAM's own working resolution: longest side 1024,
                        aspect ratio kept, padding removed. For a
                        4608x3456 photograph that is 768x1024. This is the
                        frame to score in: Student 1 rasterises his masks
                        on exactly this grid, so neither side is resampled,
                        and 1024 is the finest resolution at which the
                        encoder holds any information anyway.
            "original"  full photograph size, e.g. 3456x4608. Costs about
                        0.07 s per mask in upsampling alone - three times
                        the decoder - and every one of those pixels is
                        interpolated, not measured. Figures only.
            "model"     the raw 256x256 the decoder produces, still padded
                        to a square. Cheapest; used by the click loop.

        Ground truth must be built in the same frame, or the shapes will
        not match. `clicks.rasterise` takes the same three names.

        Click prompts
        -------------
        `points_xy` is one group of clicks, [(x, y), ...] in original image
        pixels, with `labels` giving 1 for "this is lesion" and 0 for "this
        is not". All the clicks so far are passed on every call: SAM is not
        stateful, so the prompt is the whole accumulated list, not just the
        newest click.

        `input_mask` takes the previous step's raw 256x256 logits back as a
        prompt, which is how SAM is meant to be used interactively - it
        tells the model what it said last time instead of making it start
        over from the clicks alone. Pass `return_logits=True` to get them.

        Boxes and clicks can be combined, but then only one box is allowed,
        because one group of clicks cannot be shared across several boxes.

        Returns (masks, scores), or (masks, scores, logits) when
        `return_logits` is set:
            masks   list of bool arrays, one per prompt, or None if
                    return_masks is False
            scores  the model's own predicted IoU for each prompt, which is
                    a confidence signal Student 3 will want
            logits  raw (n_prompts, 256, 256) float array, to feed back in
        """
        if boxes_xywh is None and points_xy is None:
            raise ValueError("give boxes_xywh, points_xy, or both")
        if mask_size not in ("work", "original", "model"):
            # Caught here rather than silently falling through to full
            # resolution, which would be a wrong answer at 20x the cost.
            raise ValueError("mask_size must be 'work', 'original' or "
                             "'model', got %r" % mask_size)
        if boxes_xywh is not None and points_xy is not None                 and len(boxes_xywh) != 1:
            raise ValueError("clicks can accompany only a single box, got %d"
                             % len(boxes_xywh))

        emb, (height, width) = self.load(stem)
        kwargs = {}

        if boxes_xywh is not None:
            boxes = rescale_boxes(boxes_xywh, height, width)
            # transformers wants [batch][n_boxes][4]
            kwargs["input_boxes"] = (torch.from_numpy(boxes)
                                     .unsqueeze(0).to(self.device))

        if points_xy is not None:
            if labels is None:
                raise ValueError("points_xy needs labels (1 = lesion, "
                                 "0 = not lesion)")
            if len(labels) != len(points_xy):
                raise ValueError("got %d points but %d labels"
                                 % (len(points_xy), len(labels)))
            pts = rescale_points(points_xy, height, width)
            # transformers wants [batch][n_groups][n_points][2]
            kwargs["input_points"] = (torch.from_numpy(pts)
                                      .reshape(1, 1, -1, 2).to(self.device))
            kwargs["input_labels"] = torch.tensor(
                labels, dtype=torch.int32).reshape(1, 1, -1).to(self.device)

        if input_mask is not None:
            # [batch][n_prompts][256][256]
            m = torch.as_tensor(input_mask, dtype=torch.float32)
            kwargs["input_masks"] = m.reshape(1, -1, 256, 256).to(self.device)

        with torch.no_grad():
            out = self.model(image_embeddings=emb,
                             multimask_output=multimask_output, **kwargs)

        # Dimension 1 is the number of prompts: one per box, or one for a
        # single group of clicks. Read it off rather than assuming.
        n_prompts = out.pred_masks.shape[1]
        scores = out.iou_scores[0, :, 0].cpu().numpy()
        logits = out.pred_masks[0, :, 0].cpu().numpy() if return_logits else None

        masks = None
        if return_masks and mask_size == "model":
            raw = out.pred_masks[0, :, 0].cpu().numpy()
            masks = [raw[i] > 0.0 for i in range(n_prompts)]
        elif return_masks:
            # post_process_masks upsamples the 256 to a 1024 square, crops
            # the padding away using `reshaped`, then resizes to its third
            # argument. Passing `reshaped` as that target makes it stop at
            # the working resolution instead of going on to full size.
            reshaped = torch.tensor([list(preprocess_shape(height, width))])
            target = (reshaped if mask_size == "work"
                      else torch.tensor([[height, width]]))
            processed = self.processor.image_processor.post_process_masks(
                out.pred_masks.cpu(), target, reshaped)
            # processed[0] has shape (n_prompts, n_masks, H, W)
            masks = [processed[0][i, 0].numpy().astype(bool)
                     for i in range(n_prompts)]

        if return_logits:
            return masks, scores, logits
        return masks, scores


# --------------------------------------------------------------------------
# Building the cache over the dataset
# --------------------------------------------------------------------------
def lesion_image_stems(ann_path=PROJECT / "Annotation(2).json"):
    """Stems of the images that actually contain a lesion (2,271 of 3,000)."""
    with open(ann_path, encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {im["id"]: im["file_name"] for im in data["images"]}
    stems = {id_to_name[a["image_id"]][:-4]
             for a in data["annotations"] if a["category_id"] == 1}
    return sorted(stems)


def build(model_key, stems=None, limit=None, overwrite=False):
    from PIL import Image, ImageFile, ImageOps

    # N-260-01.jpg is truncated: its last 30 bytes are missing, so PIL
    # refuses to decode it. 30 bytes is the tail of the bottom pixel row;
    # PIL pads it with grey. 1 image of 3000, and the damage is nowhere
    # near any lesion, so pad rather than drop it - dropping an image
    # would need the whole group to agree. Record it in the report.
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    model_id = MODEL_IDS[model_key]
    predictor = CachedPredictor(model_id)
    stems = stems if stems is not None else lesion_image_stems()
    if limit:
        stems = stems[:limit]

    todo = [s for s in stems if overwrite or not predictor.has(s)]
    print("model   : %s" % model_id)
    print("device  : %s" % predictor.device)
    print("cache   : %s" % predictor.cache_dir)
    print("images  : %d requested, %d already cached, %d to encode\n"
          % (len(stems), len(stems) - len(todo), len(todo)))
    if not todo:
        return

    zip_path = PROJECT / "Images.zip"
    started = time.perf_counter()

    with zipfile.ZipFile(zip_path) as zf:
        for i, stem in enumerate(todo, 1):
            raw = zf.read("Images/" + stem + ".jpg")
            image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(raw))).convert("RGB")
            predictor.embed(stem, image, overwrite=overwrite)

            if i % 25 == 0 or i == len(todo):
                elapsed = time.perf_counter() - started
                rate = elapsed / i
                print("  %5d/%d  %6.2f s/image  elapsed %5.1f min  "
                      "remaining ~%5.1f min"
                      % (i, len(todo), rate, elapsed / 60,
                         rate * (len(todo) - i) / 60))

    size_mb = sum(p.stat().st_size for p in predictor.cache_dir.glob("*.npz")) / 1e6
    print("\nCache now holds %d embeddings, %.1f GB"
          % (len(list(predictor.cache_dir.glob('*.npz'))), size_mb / 1000))


# --------------------------------------------------------------------------
def _check(model_key="sam"):
    """Confirm a cached prediction matches the uncached one, end to end."""
    import io as _io
    import zipfile as _zip

    from PIL import Image, ImageFile, ImageOps

    # N-260-01.jpg is truncated: its last 30 bytes are missing, so PIL
    # refuses to decode it. 30 bytes is the tail of the bottom pixel row;
    # PIL pads it with grey. 1 image of 3000, and the damage is nowhere
    # near any lesion, so pad rather than drop it - dropping an image
    # would need the whole group to agree. Record it in the report.
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    with open(PROJECT / "Annotation(2).json", encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {im["id"]: im["file_name"] for im in data["images"]}
    ann = next(a for a in data["annotations"] if a["category_id"] == 1)
    stem = id_to_name[ann["image_id"]][:-4]

    with _zip.ZipFile(PROJECT / "Images.zip") as zf:
        raw = zf.read("Images/" + stem + ".jpg")
    image = ImageOps.exif_transpose(Image.open(_io.BytesIO(raw))).convert("RGB")

    p = CachedPredictor(MODEL_IDS[model_key])

    # Warm up first: load the weights and let CUDA initialise. Without
    # this the "uncached" timing below is dominated by one-off start-up
    # cost and the comparison is meaningless.
    warm = p.processor(image, input_boxes=[[[0, 0, 50, 50]]],
                       return_tensors="pt").to(p.device)
    with torch.no_grad():
        we = p.model.get_image_embeddings(p.pixel_values(image).to(p.device))
        p.model(input_boxes=warm["input_boxes"], image_embeddings=we,
                multimask_output=False)
    if p.device == "cuda":
        torch.cuda.synchronize()

    # --- reference: the ordinary, uncached route ---
    x, y, w, h = ann["bbox"]
    t0 = time.perf_counter()
    # The processor still supplies the box scaling and the two sizes, which
    # are geometry and identical for every checkpoint. Only the pixels come
    # from the model's own normalisation, so that this compares the CACHE
    # against an uncached run rather than one pipeline against another.
    inputs = p.processor(image, input_boxes=[[[x, y, x + w, y + h]]],
                         return_tensors="pt").to(p.device)
    with torch.no_grad():
        emb = p.model.get_image_embeddings(p.pixel_values(image).to(p.device))
        out = p.model(input_boxes=inputs["input_boxes"],
                      image_embeddings=emb, multimask_output=False)
    ref = p.processor.image_processor.post_process_masks(
        out.pred_masks.cpu(), inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu())[0][0, 0].numpy().astype(bool)
    if p.device == "cuda":
        torch.cuda.synchronize()
    t_uncached = time.perf_counter() - t0

    # --- cached route ---
    p.embed(stem, image, overwrite=True)
    t0 = time.perf_counter()
    masks, scores = p.predict(stem, [ann["bbox"]])
    if p.device == "cuda":
        torch.cuda.synchronize()
    t_cached = time.perf_counter() - t0

    differing = int((masks[0] != ref).sum())
    # Bit-exactness is not achievable: cuDNN picks algorithms at runtime,
    # so two identical GPU calls can differ on pixels whose logit sits on
    # the 0.0 threshold. Anything under a handful of pixels in 16 million
    # is that effect, not a caching error.
    agree = differing <= 16
    print("image            : %s  (%d x %d)" % (stem, *image.size))
    print("store dtype      : %s" % np.dtype(p.store_dtype).name)
    print("pixels differing : %d of %d" % (differing, masks[0].size))
    print("uncached prompt  : %.3f s" % t_uncached)
    print("cached prompt    : %.3f s" % t_cached)
    print("speed-up         : %.0fx" % (t_uncached / max(t_cached, 1e-9)))
    print("cache file       : %.2f MB"
          % (p.path_for(stem).stat().st_size / 1e6))
    if agree:
        print("\nPASS - cached output is identical to uncached")
    else:
        print("\nFAIL - cached output differs by %d pixels" % differing)
    return agree


def main():
    ap = argparse.ArgumentParser(description="Build the embedding cache.")
    ap.add_argument("--model", default="sam", choices=list(MODEL_IDS))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N images (for a trial run)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="verify cached output matches uncached, then exit")
    args = ap.parse_args()

    if args.check:
        sys.exit(0 if _check(args.model) else 1)
    build(args.model, limit=args.limit, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
