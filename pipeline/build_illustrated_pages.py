"""
Build the illustrated base pages that step2_composite.py mixes with the text pages.

Why: the `good` class used to be text-only pages, so "there is a picture on the page"
was enough to call it `bad`. Clean pages with printed photos, logos or colour covers
were flagged. These pages go into BOTH classes (clean, and with an object on top), so
a printed picture on its own carries no information about the label.

Two sources, both keeping the book-level split (book name stays in the filename):
  real   pages with printed pictures, selected from the scan CSVs of scan_base_pages.py
  inset  text pages with a picture crop laid out on them like a printed figure: straight,
         flat, with a cleared margin. Pictures and pages come from the same split.

Pages that show a genuine object (library pocket, date slip, scanner operator's
finger) must not be labelled `good`; list them in illustrated_exclude.txt.

Usage:
  python build_illustrated_pages.py --scan Data/_scan_before.csv Data/_scan_illus.csv
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import fitz
import numpy as np
from PIL import Image

from step2_composite import (
    BASE_SRC, ILLUS_CACHE, ILLUS_SRC, SEED, SPLITS, assign_split, book_of,
    build_page_cache, load_excluded, render_page,
)

MIN_PICTURE, MIN_COLOUR = 0.05, 0.02
MIN_HARD = 0.5       # also take clean pages the scanned checkpoint is unsure about
MAX_PER_BOOK = 110
INSETS = 0.12        # inset pages per text page
CROPS = ILLUS_CACHE.with_name("_illus_crops")


def select(scan_files) -> dict[str, list[int]]:
    excluded = load_excluded()
    books = defaultdict(list)
    for path in scan_files:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["book"], int(r["page"]))
                if key in excluded:
                    continue
                if (float(r["picture"]) >= MIN_PICTURE or float(r["colour"]) >= MIN_COLOUR
                        or float(r["p_bad"]) >= MIN_HARD):
                    books[key[0]].append(key[1])
    rng = random.Random(SEED)
    return {b: sorted(p if len(p) <= MAX_PER_BOOK else rng.sample(p, MAX_PER_BOOK))
            for b, p in sorted(books.items())}


def picture_boxes(img: Image.Image):
    """Bounding boxes of solid picture regions (photos, plates, logos) on a page."""
    rgb = np.asarray(img, dtype=np.float32)
    paper = np.percentile(rgb.reshape(-1, 3), 90, axis=0).clip(60, 255)
    g = (rgb / paper).clip(0, 1).min(2)
    mask = (cv2.blur(g, (15, 15)) < 0.72).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = g.shape
    for x, y, w, h, area in stats[1:n]:
        if area > 0.7 * w * h and 0.015 < w * h / (W * H) < 0.6 and 0.3 < w / h < 3.5:
            yield x, y, x + w, y + h


def render_book(task):
    book, pages = task
    src = next(d / f"{book}.pdf" for d in (ILLUS_SRC, BASE_SRC) if (d / f"{book}.pdf").exists())
    doc = fitz.open(src)
    for p in pages:
        img = render_page(doc[p])
        img.save(ILLUS_CACHE / f"{book}__p{p:04d}.jpg", quality=90)
        for i, box in enumerate(picture_boxes(img)):
            img.crop(box).save(CROPS / f"{book}__p{p:04d}_{i}.jpg", quality=92)
    doc.close()


def save_inset(task) -> None:
    page_path, crop_paths, seed = task
    rng = random.Random(seed)
    page = Image.open(page_path).convert("RGB")
    W, H = page.size
    paper = tuple(int(v) for v in np.percentile(np.asarray(page).reshape(-1, 3), 85, axis=0))
    ink = np.asarray(page.convert("L")) < 0.6 * np.mean(paper)
    blank_row = ink[:, int(0.08 * W):int(0.92 * W)].mean(1) < 0.004
    used = []  # cleared vertical bands; printed figures never overlap
    for crop_path in crop_paths:
        pic = Image.open(crop_path).convert("RGB")
        s = min(rng.uniform(0.15, 0.75) * W / pic.width, 0.45 * H / pic.height)
        pic = pic.resize((max(8, int(pic.width * s)), max(8, int(pic.height * s))), Image.LANCZOS)
        if rng.random() < 0.3:
            pic = pic.convert("L").convert("RGB")
        # snap to the layout: left column, centred, or right column
        mx = int(0.10 * W)
        x = rng.choice([mx, (W - pic.width) // 2, W - mx - pic.width])
        y = int(rng.uniform(0.08, 0.92 - pic.height / H) * H)
        m = int(rng.uniform(0.012, 0.03) * H)
        if any(y - m < bottom and y + pic.height + m > top for top, bottom in used):
            continue
        used.append((y - m, y + pic.height + m))
        # Clear whole text lines only: a straight edge cutting through text is what an
        # object on the page looks like, and must never appear in a clean page.
        top, bottom = y - m, y + pic.height + m
        while top > 0 and not blank_row[top]:
            top -= 1
        while bottom < H - 1 and not blank_row[bottom]:
            bottom += 1
        page.paste(paper, (0, max(top, 0), W, bottom))
        page.paste(pic, (x, y))
    stem = f"{Path(page_path).stem}_inset{seed % 100000:05d}"
    page.save(ILLUS_CACHE / f"{stem}.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for d in (ILLUS_CACHE, CROPS):  # rebuild from scratch: stale pages would leak in
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    books = select(args.scan)
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(render_book, books.items()))
        real = defaultdict(int)
        for b, pages in books.items():
            real[assign_split(f"book:{b}")] += len(pages)

        crops, text = defaultdict(list), defaultdict(list)
        for c in sorted(CROPS.glob("*.jpg")):
            crops[assign_split(f"book:{book_of(c)}")].append(str(c))
        for p in build_page_cache():
            text[assign_split(f"book:{book_of(p)}")].append(str(p))
        rng = random.Random(SEED)
        tasks = []
        for s in SPLITS:
            for page in rng.sample(text[s], int(INSETS * len(text[s]))):
                k = rng.choice([1, 1, 2, 3])
                tasks.append((page, rng.choices(crops[s], k=k), rng.randrange(2**31)))
        list(ex.map(save_inset, tasks, chunksize=8))
    print("real illustrated pages:", dict(real))
    print("picture crops:", {s: len(crops[s]) for s in SPLITS}, "| inset pages:", len(tasks))


if __name__ == "__main__":
    main()
