"""Turn the recorded demo GIF into a storyboard figure for the report.

A PDF cannot play an animation, and a reader with no Python installed
cannot run the app. So the report carries the session as a strip of
stills, which works on paper and offline, and links to the GIF for
anyone reading on a screen.

    python scripts/figure_demo_storyboard.py

Reads outputs/demo/demo_sam_medsam.gif, writes
outputs/figures/demo_storyboard.png.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent
GIF = PROJECT / "outputs" / "demo" / "demo_sam_medsam.gif"
OUT = PROJECT / "outputs" / "figures" / "demo_storyboard.png"

# (frame index, caption). Chosen by eye from the 17 recorded frames.
PICKS = [
    (0, "1. The app, nothing loaded"),
    (3, "2. Filter the 3,349 dataset lesions"),
    (6, "3. Load a lesion from the dataset"),
    (9, "4. Draw roughly over the lesion"),
    (12, "5. The box prompt is sent"),
    (16, "6. Mask (amber) against expert outline (green)"),
]

COLS, PAD, LABEL_H, BG = 2, 14, 30, (255, 255, 255)
BORDER, INK = (205, 205, 205), (17, 24, 39)


def load_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    if not GIF.exists():
        raise SystemExit("No recording at %s" % GIF)
    gif = Image.open(GIF)
    n_frames = gif.n_frames

    tiles = []
    for idx, caption in PICKS:
        gif.seek(min(idx, n_frames - 1))
        im = gif.convert("RGB")
        # crop away the browser chrome at the very top of the capture
        w, h = im.size
        im = im.crop((0, 0, w, h)).resize((w // 2, h // 2), Image.LANCZOS)
        tiles.append((im, caption))

    tw, th = tiles[0][0].size
    rows = (len(tiles) + COLS - 1) // COLS
    W = COLS * tw + (COLS + 1) * PAD
    H = rows * (th + LABEL_H) + (rows + 1) * PAD
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    font = load_font(17)

    for i, (im, caption) in enumerate(tiles):
        c, r = i % COLS, i // COLS
        x = PAD + c * (tw + PAD)
        y = PAD + r * (th + LABEL_H + PAD)
        draw.text((x + 1, y), caption, font=font, fill=INK)
        sheet.paste(im, (x, y + LABEL_H))
        draw.rectangle([x, y + LABEL_H, x + tw - 1, y + LABEL_H + th - 1],
                       outline=BORDER, width=1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT, quality=92)
    print("wrote %s (%d x %d, from %d frames)" % (OUT.name, W, H, n_frames))


if __name__ == "__main__":
    main()
