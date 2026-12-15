"""
Score every page of the base books with a checkpoint and measure its picture content.

Used to (a) measure false flags on clean illustrated pages, per split, and (b) find
the illustrated pages that step2_composite.py adds to the dataset. Writes one CSV row
per page: book, page, split, ink, colour, picture, p_bad.

  ink     = dark-pixel fraction (the filter step2 uses for text pages)
  colour  = fraction of strongly saturated pixels
  picture = fraction of 32px tiles that are mid-tone/textured rather than paper + text

Usage:
  python scan_base_pages.py --out Data/_scan.csv [--ckpt path.pt] [--src folder]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

from step2_composite import BASE_SRC, assign_split, ink_fraction, render_page

CKPT = Path(__file__).with_name("fo_classifier_effv2s.pt")
CHUNK = 24


def picture_stats(img: Image.Image) -> tuple[float, float]:
    """Return (colour, picture) fractions, measured relative to the paper colour."""
    small = img.resize((img.width // 2, img.height // 2), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32)
    # normalise by paper colour so yellowed paper does not count as colour
    paper = np.percentile(rgb.reshape(-1, 3), 90, axis=0).clip(60, 255)
    rgb = (rgb / paper).clip(0, 1)
    colour = float(((rgb.max(2) - rgb.min(2)) > 0.25).mean())
    g = rgb.mean(2)
    t = 16
    h, w = (g.shape[0] // t) * t, (g.shape[1] // t) * t
    tiles = g[:h, :w].reshape(h // t, t, w // t, t).swapaxes(1, 2).reshape(-1, t * t)
    # text tiles keep some paper-white pixels; picture tiles are mostly not white
    picture = float((np.percentile(tiles, 75, axis=1) < 0.80).mean())
    return colour, picture


def load_chunk(task):
    pdf, pages, size = task
    out = []
    doc = fitz.open(pdf)
    for p in pages:
        try:
            img = render_page(doc[p])
        except Exception as exc:  # damaged page: report and skip
            print(f"  skip {Path(pdf).name} p{p}: {exc}")
            continue
        colour, picture = picture_stats(img)
        small = np.asarray(img.resize((size, size), Image.BILINEAR))
        out.append((Path(pdf).stem, p, ink_fraction(img), colour, picture, small))
    doc.close()
    return out


def main():
    import torch

    from infer_foreign_objects import MEAN, STD

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--src", default=str(BASE_SRC))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    from torchvision import models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = models.efficientnet_v2_s()
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    bad = ck["classes"].index("bad")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    tasks = []
    for pdf in sorted(Path(args.src).glob("*.pdf")):
        with fitz.open(pdf) as doc:
            n = len(doc)
        tasks += [(str(pdf), range(i, min(i + CHUNK, n)), ck["img"]) for i in range(0, n, CHUNK)]

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for chunk in ex.map(load_chunk, tasks):
            if not chunk:
                continue
            x = torch.from_numpy(np.stack([c[5] for c in chunk])).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
            with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                probs = torch.softmax(model(x).float(), 1)[:, bad].cpu().tolist()
            for (book, p, ink, colour, pic, _), prob in zip(chunk, probs):
                rows.append([book, p, assign_split(f"book:{book}"),
                             f"{ink:.4f}", f"{colour:.4f}", f"{pic:.4f}", f"{prob:.4f}"])
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["book", "page", "split", "ink", "colour", "picture", "p_bad"])
        w.writerows(rows)
    print(f"{len(rows)} pages -> {args.out}")


if __name__ == "__main__":
    main()
