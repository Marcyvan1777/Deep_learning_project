"""
Stretch goal 1 (Project A brief): fine-tune the mask decoder on a small
training subset.

What is trained
---------------
SAM is three blocks: image encoder (ViT-B, 89.7 M params), prompt encoder
(6.2 k), mask decoder (4.1 M). The brief asks for the decoder only, which
is also the only block that can be trained on this machine: the image
encoder is frozen, so its output is read straight from the embedding
cache and never recomputed. One training step is therefore a 4 MB disk
read plus a forward and backward pass through 4.1 M parameters.

    frozen   vision_encoder    89,670,912 params   (cached, never run)
    frozen   prompt_encoder         6,220 params
    TRAINED  mask_decoder       4,058,340 params

Data
----
Student 1's patient-level split, unchanged:

    train   2,330 lesions on 1,594 images
    test    1,019 lesions on   676 images
    patients shared between the two: 0

10% of the TRAIN patients are held out as a validation set for choosing
the epoch. The test split is read once, at the end, by --evaluate.

Prompt
------
The annotation file's own `bbox`, the same prompt the zero-shot runs
used, so the only thing that changes between the two numbers is the
decoder's weights.

Loss
----
Dice + binary cross-entropy on the decoder's native 256x256 logits,
against Student 1's mask downsampled into the same padded square frame
(`groundtruth.load_mask(frame="model")`). This is MedSAM's own recipe.

Scoring
-------
Never at 256. Predictions are upsampled and the padding cropped exactly
as in inference, then scored in the work frame (longest side 1024) that
every other number in this project is measured in, with the group's
`oralseg.metrics`. So the fine-tuned Dice and the zero-shot Dice are
comparable figures, not two different measurements.

Usage
-----
    python scripts/finetune_decoder.py --model sam    --epochs 12
    python scripts/finetune_decoder.py --model medsam --epochs 12
    python scripts/finetune_decoder.py --model sam    --evaluate
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import groundtruth as gt                                   # noqa: E402
from embeddings import CachedPredictor, MODEL_IDS, preprocess_shape  # noqa: E402

sys.path.insert(0, str(PROJECT / "src"))
from oralseg import metrics as M                           # noqa: E402

OUT = PROJECT / "outputs" / "finetune"
CKPT = PROJECT / "cache" / "finetune"
VAL_FRACTION = 0.10
SEED = 0


# ----------------------------------------------------------------- data
def split_train_val(rows, seed=SEED, fraction=VAL_FRACTION):
    """Hold out whole patients, never whole images: two lesions of one
    patient in different halves would leak the same mouth."""
    patients = sorted({r["patient"] for r in rows})
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)
    n_val = max(1, int(round(len(patients) * fraction)))
    val_patients = set(patients[:n_val])
    train = [r for r in rows if r["patient"] not in val_patients]
    val = [r for r in rows if r["patient"] in val_patients]
    return train, val, len(val_patients), len(patients)


class LesionBatches:
    """Streams (embedding, box, target) from the cache in shuffled batches.

    Grouped by image: lesions sharing a photograph are kept in the same
    batch, so one 4 MB read serves all of them.
    """

    def __init__(self, rows, predictor, batch_size, shuffle=True, seed=SEED):
        self.rows = rows
        self.p = predictor
        self.bs = batch_size
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return (len(self.rows) + self.bs - 1) // self.bs

    def _order(self):
        by_image = {}
        for r in self.rows:
            by_image.setdefault(r["stem"], []).append(r)
        stems = list(by_image)
        if self.shuffle:
            self.rng.shuffle(stems)
        out = []
        for s in stems:
            out.extend(by_image[s])
        return out

    def __iter__(self):
        order = self._order()
        for i in range(0, len(order), self.bs):
            chunk = order[i:i + self.bs]
            embs, boxes, targets = [], [], []
            for r in chunk:
                emb, (h, w) = self.p.load(r["stem"])
                embs.append(emb[0])                       # (256, 64, 64)
                nh, nw = preprocess_shape(h, w)
                sx, sy = nw / w, nh / h
                x, y, bw, bh = r["bbox"]
                boxes.append([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy])
                targets.append(gt.load_mask(r["stem"], r["ann_id"], frame="model"))
            yield (torch.stack(embs),
                   torch.tensor(boxes, dtype=torch.float32)[:, None, :],
                   torch.from_numpy(np.stack(targets)).float(),
                   chunk)


# ----------------------------------------------------------------- loss
def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(-2, -1)) + eps
    den = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) + eps
    return (1 - num / den).mean()


def seg_loss(logits, target):
    return dice_loss(logits, target) + F.binary_cross_entropy_with_logits(logits, target)


# ---------------------------------------------------------------- model
def build(model_key, device):
    from transformers import SamModel

    model = SamModel.from_pretrained(MODEL_IDS[model_key]).to(device)
    for p in model.vision_encoder.parameters():
        p.requires_grad_(False)
    for p in model.prompt_encoder.parameters():
        p.requires_grad_(False)
    model.vision_encoder.eval()
    model.prompt_encoder.eval()
    return model


def forward_logits(model, embs, boxes):
    """(B, 256, 64, 64) + (B, 1, 4) -> (B, 256, 256) logits."""
    out = model(image_embeddings=embs, input_boxes=boxes, multimask_output=False)
    return out.pred_masks[:, 0, 0]


def n_params(module):
    return sum(p.numel() for p in module.parameters())


# ------------------------------------------------------------ evaluation
@torch.no_grad()
def dice_at_256(model, batches, device):
    """Cheap validation signal, in the decoder's own frame."""
    model.mask_decoder.eval()
    num = den = 0.0
    for embs, boxes, targets, _ in batches:
        logits = forward_logits(model, embs.to(device), boxes.to(device))
        pred = (logits > 0).float().cpu()
        num += (2 * (pred * targets).sum(dim=(-2, -1))).sum().item()
        den += (pred.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1))).sum().item()
    model.mask_decoder.train()
    return num / max(den, 1e-8)


@torch.no_grad()
def evaluate(model, rows, predictor, device, boundary=False):
    """Score in the work frame, the frame every other number uses."""
    model.eval()
    out = []
    for i, r in enumerate(rows, 1):
        emb, (h, w) = predictor.load(r["stem"])
        nh, nw = preprocess_shape(h, w)
        sx, sy = nw / w, nh / h
        x, y, bw, bh = r["bbox"]
        box = torch.tensor([[[x * sx, y * sy, (x + bw) * sx, (y + bh) * sy]]],
                           dtype=torch.float32, device=device)
        logits = forward_logits(model, emb, box)           # (1, 256, 256)
        # Same route as inference: 256 -> 1024 square, crop the padding, -> work.
        up = F.interpolate(logits[:, None], (1024, 1024), mode="bilinear",
                           align_corners=False)[..., :nh, :nw]
        pred = (up[0, 0] > 0).cpu().numpy()
        truth = gt.load_mask(r["stem"], r["ann_id"], frame="work")
        rec = dict(instance_id=r["instance_id"], stem=r["stem"], ann_id=r["ann_id"],
                   patient=r["patient"], split=r["split"], class4=r["class4"])
        if boundary:
            rec.update(M.all_metrics(pred, truth))
        else:
            rec["dice"] = M.dice(pred, truth)
            rec["iou"] = M.iou(pred, truth)
        out.append(rec)
        if i % 200 == 0:
            print("    scored %d/%d" % (i, len(rows)), flush=True)
    model.train()
    return out


# ----------------------------------------------------------------- train
def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT / ("decoder_%s.pt" % args.model)

    lock = CKPT / ("%s.lock" % args.model)
    if lock.exists() and not args.evaluate:
        sys.exit("Another run for %s is in progress (%s). Delete that file "
                 "if you are sure it is stale." % (args.model, lock))
    if not args.evaluate:
        lock.write_text(str(time.time()), encoding="utf-8")

    predictor = CachedPredictor(MODEL_IDS[args.model], device=device)
    model = build(args.model, device)

    # flush=True everywhere: redirected stdout is block-buffered, so an
    # unflushed header makes a running job look like a crashed one, and
    # that mistake is how two copies of this script end up racing for the
    # same checkpoint.
    print("model            : %s" % MODEL_IDS[args.model], flush=True)
    print("device           : %s" % device, flush=True)
    print("frozen encoder   : %11d params" % n_params(model.vision_encoder), flush=True)
    print("frozen prompts   : %11d params" % n_params(model.prompt_encoder), flush=True)
    print("TRAINED decoder  : %11d params" % n_params(model.mask_decoder), flush=True)

    test_rows = gt.load_lesions(split="test")

    if args.evaluate:
        if not ckpt_path.exists():
            sys.exit("No checkpoint at %s. Train first." % ckpt_path)
        state = torch.load(ckpt_path, map_location=device)
        model.mask_decoder.load_state_dict(state["mask_decoder"])
        print("loaded epoch %d (val Dice %.4f)" % (state["epoch"], state["val_dice"]))
        print("\nscoring %d test lesions, work frame%s"
              % (len(test_rows), ", with HD95 and NSD" if args.boundary else ""))
        recs = evaluate(model, test_rows, predictor, device, boundary=args.boundary)
        write_results(args, recs, tag="finetuned")
        return

    all_train = gt.load_lesions(split="train")
    train_rows, val_rows, n_val_pat, n_pat = split_train_val(all_train)
    print("\ntrain            : %4d lesions, %3d images, %3d patients"
          % (len(train_rows), len({r['stem'] for r in train_rows}),
             n_pat - n_val_pat))
    print("val (held out)   : %4d lesions, %3d images, %3d patients"
          % (len(val_rows), len({r['stem'] for r in val_rows}), n_val_pat))
    print("test (untouched) : %4d lesions, %3d images"
          % (len(test_rows), len({r['stem'] for r in test_rows})))
    assert not ({r["patient"] for r in train_rows} & {r["patient"] for r in val_rows})
    assert not ({r["patient"] for r in train_rows} & {r["patient"] for r in test_rows})

    train_batches = LesionBatches(train_rows, predictor, args.batch, shuffle=True)
    val_batches = LesionBatches(val_rows, predictor, args.batch, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.mask_decoder.parameters()],
                            lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    model.mask_decoder.train()
    base_val = dice_at_256(model, val_batches, device)
    print("\nepoch  0 (zero-shot)            val Dice@256 %.4f" % base_val)

    best = {"val_dice": base_val, "epoch": 0,
            "mask_decoder": {k: v.detach().cpu().clone()
                             for k, v in model.mask_decoder.state_dict().items()}}
    history = [{"epoch": 0, "train_loss": None, "val_dice_256": base_val,
                "lr": args.lr}]

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        total, seen = 0.0, 0
        for embs, boxes, targets, chunk in train_batches:
            logits = forward_logits(model, embs.to(device), boxes.to(device))
            loss = seg_loss(logits, targets.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.mask_decoder.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(chunk)
            seen += len(chunk)
        sched.step()
        v = dice_at_256(model, val_batches, device)
        mark = ""
        if v > best["val_dice"]:
            best = {"val_dice": v, "epoch": epoch,
                    "mask_decoder": {k: p.detach().cpu().clone()
                                     for k, p in model.mask_decoder.state_dict().items()}}
            mark = "  <- best"
        history.append({"epoch": epoch, "train_loss": total / seen,
                        "val_dice_256": v, "lr": sched.get_last_lr()[0]})
        print("epoch %2d  loss %.4f  val Dice@256 %.4f  %5.1f s%s"
              % (epoch, total / seen, v, time.perf_counter() - t0, mark), flush=True)

    torch.save({"mask_decoder": best["mask_decoder"], "epoch": best["epoch"],
                "val_dice": best["val_dice"], "model_id": MODEL_IDS[args.model],
                "args": vars(args)}, ckpt_path)
    print("\nbest epoch %d, val Dice@256 %.4f -> %s"
          % (best["epoch"], best["val_dice"], ckpt_path))
    (OUT / ("history_%s.json" % args.model)).write_text(
        json.dumps(history, indent=2), encoding="utf-8")

    model.mask_decoder.load_state_dict(best["mask_decoder"])
    print("\nscoring %d test lesions, work frame" % len(test_rows))
    recs = evaluate(model, test_rows, predictor, device, boundary=args.boundary)
    write_results(args, recs, tag="finetuned")


def write_results(args, recs, tag):
    import csv as _csv
    path = OUT / ("per_lesion_%s_%s.csv" % (args.model, tag))
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = _csv.DictWriter(f, fieldnames=list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)
    d = np.array([r["dice"] for r in recs])
    print("\n%s on the test split: Dice %.4f  IoU %.4f  (n = %d)"
          % (tag, d.mean(), np.mean([r["iou"] for r in recs]), len(recs)))
    print("-> %s" % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sam", choices=list(MODEL_IDS))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--boundary", action="store_true",
                    help="also compute HD95 and NSD (slower)")
    args = ap.parse_args()
    try:
        run(args)
    finally:
        # Released even on a crash, so an ordinary failure does not leave a
        # lock that blocks the next attempt.
        (CKPT / ("%s.lock" % args.model)).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
