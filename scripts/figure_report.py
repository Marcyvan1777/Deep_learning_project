"""Figures for the report that no other script produces.

The deck draws its charts natively in PowerPoint, so the numbers behind
them existed only inside build_deck.js. The report needs them as images,
and it needs one chart nothing else has: the distribution of predicted
area against true area, which is the evidence for the explanation in the
discussion.

    python scripts/figure_report.py            # all four
    python scripts/figure_report.py --skip-area  # reuse the saved CSV

Writes to outputs/figures/ and caches the area measurement in
outputs/analysis/area_ratio.csv so the last figure can be redrawn in a
second instead of two minutes.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

FIG = PROJECT / "outputs" / "figures"
ANALYSIS = PROJECT / "outputs" / "analysis"

SAM_C, MED_C = "#2563EB", "#D97706"
INK, MUTED, GRID = "#111827", "#6B7280", "#E5E7EB"
PRE_C, POST_C = "#9CA3AF", "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def finish(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, fontsize=11.5, color=INK, pad=10, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out.name)


# ----------------------------------------------------------------- jitter
def fig_jitter():
    d = pd.read_csv(PROJECT / "outputs" / "jitter" / "per_prediction.csv.gz")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    levels = [0.0, 0.1, 0.2]
    xs = np.arange(3)
    for m, c, lab in [("sam", SAM_C, "SAM"), ("medsam", MED_C, "MedSAM")]:
        means = [d[(d.model == m) & (d.level == L)].dice.mean() for L in levels]
        a1.plot(xs, means, "-o", color=c, linewidth=2.2, markersize=6, label=lab)
        for x, v in zip(xs, means):
            a1.annotate("%.3f" % v, (x, v), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8.5, color=c)
        # within-lesion spread at each level
        sp = [d[(d.model == m) & (d.level == L)]
              .groupby(["stem", "ann_id"]).dice.std().mean() for L in levels]
        a2.plot(xs, sp, "-o", color=c, linewidth=2.2, markersize=6, label=lab)
    for a in (a1, a2):
        a.set_xticks(xs)
        a.set_xticklabels(["exact box", "moved 10%", "moved 20%"])
    a1.set_ylim(0.50, 0.87)
    a1.legend(frameon=False, fontsize=9.5)
    finish(a1, "Mean Dice as the box degrades", "Mean Dice")
    finish(a2, "Disagreement among the ten draws of one lesion",
           "Within-lesion sd of Dice")
    save(fig, "report_jitter.png")


# ----------------------------------------------------------------- clicks
def fig_clicks():
    rows = {
        "sam": [0.4608, 0.6096, 0.7083, 0.7716, 0.8105, 0.8366, 0.8546,
                0.8673, 0.8766, 0.8816, 0.8858, 0.8887, 0.8916, 0.8934,
                0.8947, 0.8957, 0.8968, 0.8971, 0.8978, 0.8982],
        "medsam": [0.1052, 0.2042, 0.2670, 0.3165, 0.3551, 0.3818, 0.4005,
                   0.4154, 0.4259, 0.4325, 0.4373, 0.4405, 0.4407, 0.4408,
                   0.4398, 0.4386, 0.4365, 0.4338, 0.4311, 0.4277],
    }
    k = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.axhline(0.8, color=MUTED, linestyle="--", linewidth=1,
               label="acceptability (Dice 0.8)")
    for m, c, lab in [("sam", SAM_C, "SAM"), ("medsam", MED_C, "MedSAM")]:
        ax.plot(k, rows[m], "-o", color=c, linewidth=2.2, markersize=4, label=lab)
    ax.annotate("MedSAM peaks at click 14,\nthen declines",
                xy=(14, 0.4408), xytext=(10.4, 0.60), fontsize=8.5, color=MED_C,
                arrowprops=dict(arrowstyle="->", color=MED_C, linewidth=1))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    finish(ax, "Mean Dice after N corrective clicks", "Mean Dice",
           "Clicks placed by the simulated annotator")
    save(fig, "report_clicks.png")


# -------------------------------------------------------------- fine-tune
def fig_finetune():
    classes = ["cancer", "normal variation", "OPMD", "all"]
    n = [51, 365, 603, 1019]
    sam = [(0.8462, 0.8897), (0.7145, 0.8469), (0.6941, 0.8459), (0.7090, 0.8485)]
    med = [(0.8597, 0.8859), (0.7936, 0.8417), (0.7829, 0.8378), (0.7906, 0.8416)]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    for ax, data, name, c in [(axes[0], sam, "SAM", SAM_C),
                              (axes[1], med, "MedSAM", MED_C)]:
        x = np.arange(len(classes))
        pre = [a for a, _ in data]
        post = [b for _, b in data]
        ax.bar(x - 0.19, pre, 0.36, color=PRE_C, label="zero-shot")
        ax.bar(x + 0.19, post, 0.36, color=c, label="trained decoder")
        for xi, (a, b) in zip(x, data):
            ax.annotate("+%.3f" % (b - a), (xi, max(a, b)),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(["%s\nn=%d" % (c2, m) for c2, m in zip(classes, n)],
                           fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        finish(ax, name, "Mean Dice" if name == "SAM" else None)
    save(fig, "report_finetune.png")


# ------------------------------------------------------------------ areas
def measure_areas(n_sample=300, seed=0):
    import torch
    import groundtruth as gt
    from embeddings import CachedPredictor, MODEL_IDS
    from boundary_run import predict_work
    from transformers import SamModel

    rows = gt.load_lesions(split="test")
    rng = np.random.RandomState(seed)
    rows = [rows[i] for i in sorted(rng.choice(len(rows), n_sample, replace=False))]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = []
    for mk in ["sam", "medsam"]:
        for trained in [False, True]:
            model = SamModel.from_pretrained(MODEL_IDS[mk]).to(dev).eval()
            if trained:
                ck = PROJECT / "cache" / "finetune" / ("decoder_%s.pt" % mk)
                if not ck.exists():
                    print("no checkpoint for %s, skipping trained" % mk)
                    del model
                    continue
                model.mask_decoder.load_state_dict(
                    torch.load(ck, map_location=dev)["mask_decoder"])
            pred = CachedPredictor(MODEL_IDS[mk], device=dev)
            for r in rows:
                m, _ = predict_work(pred, model, r, dev)
                t = gt.load_mask(r["stem"], r["ann_id"], frame="work")
                recs.append({"model": mk, "trained": trained,
                             "instance_id": r["instance_id"], "class4": r["class4"],
                             "pred_area": int(m.sum()), "true_area": int(t.sum())})
            print("  %s %s done" % (mk, "trained" if trained else "zero-shot"),
                  flush=True)
            del model, pred
            torch.cuda.empty_cache()
    df = pd.DataFrame(recs)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANALYSIS / "area_ratio.csv", index=False)
    return df


def fig_area(df):
    df = df.copy()
    df["ratio"] = df.pred_area / df.true_area.clip(lower=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    bins = np.linspace(0, 2.2, 45)
    for ax, trained, title in [
            (a1, False, "Zero-shot: SAM's masks are too small"),
            (a2, True, "After training: that error is gone")]:
        for m, c, lab in [("sam", SAM_C, "SAM"), ("medsam", MED_C, "MedSAM")]:
            s = df[(df.model == m) & (df.trained == trained)].ratio.clip(0, 2.2)
            if len(s) == 0:
                continue
            ax.hist(s, bins=bins, color=c, alpha=0.5, label=lab)
        ax.axvline(1.0, color=INK, linestyle="--", linewidth=1.1)
        ax.axvspan(0, 0.7, color="#EF4444", alpha=0.07)
        ax.annotate("too small", (0.33, ax.get_ylim()[1] * 0.92), fontsize=8.5,
                    color="#B91C1C", ha="center")
        ax.legend(frameon=False, fontsize=9.5)
        finish(ax, title, "Lesions" if not trained else None,
               "Predicted area / expert area")
    save(fig, "report_area.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-area", action="store_true",
                    help="reuse outputs/analysis/area_ratio.csv")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_jitter()
    fig_clicks()
    fig_finetune()
    cached = ANALYSIS / "area_ratio.csv"
    if args.skip_area and cached.exists():
        fig_area(pd.read_csv(cached))
    else:
        fig_area(measure_areas())


if __name__ == "__main__":
    main()
