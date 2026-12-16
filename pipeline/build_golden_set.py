"""
Build the golden set that checks the blank, skew and folded-corner detectors.

Base pages are real scans from Data/_base_src and Data/_illus_src, rendered exactly as
the app renders them (settings.report_dpi). Labels are known by construction:

  blank  real blank leaves and real near-blank pages (half-titles, dedications, lone
         page numbers, covers), labelled by eye in golden_blank_labels.csv
  skew   clean pages straightened, then rotated by a known angle. 3 degrees and more is
         a defect, 1 degree and less is not; the range between is left out on purpose
  fold   clean pages with a corner folded over (flap visible) or folded behind (flap
         hidden), on several backdrops. Negatives include black scan borders and pages
         lying slightly crooked on a black bed

Books are split into dev and test. Tune on dev only; report test.

Limit: folds and rotations are synthetic. Real folded scans may look different.

Usage:
  python pipeline/build_golden_set.py            # -> Data/_golden/{images,manifest.csv}
"""
import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import fitz
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "Data"
OUT = DATA / "_golden"
STAGING = DATA / "_golden_building"  # becomes OUT only when complete
LABELS = Path(__file__).with_name("golden_blank_labels.csv")
DPI = 150                 # settings.report_dpi
SEED = 2026
PER_BOOK = 8              # candidate clean pages per book
N_PER_SPLIT = 160         # positives and negatives, for skew and for fold
SKEW_BAD = (3, 4, 5, 7, 10, 15)
SKEW_OK = (0, 0, 0.5, 1.0)
FIELDS = ["file", "task", "split", "label", "kind", "book", "page", "angle", "corner", "leg", "backdrop"]


def split_of(book: str) -> str:
    return "dev" if hashlib.md5(f"golden:{book}".encode()).digest()[0] % 2 else "test"


def render(src: str, book: str, page: int) -> np.ndarray:
    with fitz.open(DATA / src / f"{book}.pdf") as doc:
        pix = doc[page].get_pixmap(matrix=fitz.Matrix(DPI / 72, DPI / 72), alpha=False)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def rotate(img, angle, fill, expand=False):
    """Rotate clockwise by `angle` degrees."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    W, H = w, h
    if expand:
        c, s = abs(m[0, 0]), abs(m[0, 1])
        W, H = int(h * s + w * c), int(h * c + w * s)
        m[:, 2] += ((W - w) / 2, (H - h) / 2)
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_CUBIC, borderValue=tuple(map(int, fill)))


def native_angle(img):
    """Clockwise tilt of the text lines, or None when there are too few lines to tell.

    Brute-force row-projection sharpness. Deliberately separate from the app's
    detector, so that a detector error cannot leak into the labels."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=900 / g.shape[0], fy=900 / g.shape[0], interpolation=cv2.INTER_AREA)
    h, w = g.shape
    ink = (g < 0.65 * np.percentile(g, 90)).astype(np.float32)
    ink[:, : int(0.1 * w)] = ink[:, int(0.9 * w):] = 0
    ink[: int(0.06 * h)] = ink[int(0.94 * h):] = 0
    if not 0.02 < ink.mean() < 0.2:
        return None
    angles = np.arange(-3, 3.01, 0.1)
    score = []
    for a in angles:
        rows = rotate(ink, -a, (0,)).sum(1)
        score.append(float(((rows[1:] - rows[:-1]) ** 2).sum()))
    best = int(np.argmax(score))
    if score[best] < 2.0 * np.median(score) or abs(angles[best]) > 2.5:
        return None
    return float(angles[best])


def candidates(book_path):
    """Clean, text-bearing pages of one book with their measured tilt."""
    src, book = book_path.parent.name, book_path.stem
    with fitz.open(book_path) as doc:
        n = len(doc)
    pages = list(range(int(0.05 * n), int(0.95 * n)))
    random.Random(f"{SEED}{book}").shuffle(pages)
    out = []
    for p in pages[:40]:
        if len(out) == PER_BOOK:
            break
        try:
            a = native_angle(render(src, book, p))
        except Exception as exc:  # damaged page
            print(f"  skip {book} p{p}: {exc}")
            continue
        if a is not None:
            out.append((src, book, p, a))
    return out


def paper_of(img):
    h, w = img.shape[:2]
    mid = img[int(.05 * h):int(.95 * h), int(.05 * w):int(.95 * w)].reshape(-1, 3)
    return np.percentile(mid, 70, axis=0)


def add_fold(img, other, corner, leg, theta, backdrop, flap, rng):
    """Fold one corner. `leg` is a fraction of the page width."""
    flip = {"top-left": None, "top-right": 1, "bottom-left": 0, "bottom-right": -1}[corner]
    if flip is not None:
        img, other = cv2.flip(img, flip), cv2.flip(other, flip)
    h, w = img.shape[:2]
    a = leg * w
    b = a * np.tan(np.radians(theta))
    paper = paper_of(img)
    noise = np.random.default_rng(rng.randrange(2**31))

    def mask(pts):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return cv2.GaussianBlur(m.astype(np.float32) / 255, (3, 3), 0)[..., None]

    out = img.astype(np.float32)
    if backdrop == "next_page":
        under = cv2.resize(other, (w, h)).astype(np.float32) * rng.uniform(0.85, 0.97)
    else:
        level = {"black": rng.uniform(5, 40), "grey": rng.uniform(80, 150), "white": 255}[backdrop]
        under = np.full_like(out, level) + noise.normal(0, 2, (h, w, 1))
    cut = mask([(0, 0), (a, 0), (0, b)])
    if flap:
        # the corner point mirrored across the fold line
        k = a * b / (a * a + b * b)
        tip = (2 * k * b, 2 * k * a)
        fm = mask([(a, 0), (0, b), tip])
        shadow = cv2.GaussianBlur(fm, (0, 0), w * 0.006)[..., None] * rng.uniform(0.15, 0.45)
        out *= 1 - shadow * (1 - fm)
        # back of the sheet: paper, with the print on the reverse faintly showing
        back = paper * rng.uniform(0.88, 0.99) + noise.normal(0, 1.5, (h, w, 1))
        back = back - (paper.mean() - cv2.GaussianBlur(cv2.flip(img, 1), (0, 0), 2).mean(2, keepdims=True)) * 0.08
        out = out * (1 - fm) + back * fm
    out = out * (1 - cut) + under * cut
    crease = np.zeros((h, w), np.float32)
    cv2.line(crease, (int(a), 0), (0, int(b)), 1.0, 2, cv2.LINE_AA)
    out *= 1 - cv2.GaussianBlur(crease, (3, 3), 0)[..., None] * rng.uniform(0.1, 0.4)
    out = out.clip(0, 255).astype(np.uint8)
    return cv2.flip(out, flip) if flip is not None else out


def add_border(img, rng):
    """Black scan borders: strips of uneven width on one to four sides."""
    out = img.copy()
    h, w = img.shape[:2]
    for side in rng.sample("LRTB", rng.randint(1, 4)):
        t0, t1 = (rng.uniform(0.005, 0.05) * w for _ in range(2))
        pts = {"L": [(0, 0), (t0, 0), (t1, h), (0, h)], "R": [(w, 0), (w - t0, 0), (w - t1, h), (w, h)],
               "T": [(0, 0), (w, 0), (w, t0), (0, t1)], "B": [(0, h), (w, h), (w, h - t0), (0, h - t1)]}[side]
        cv2.fillPoly(out, [np.int32(pts)], (rng.randint(0, 35),) * 3)
    return out


def make(task):
    cv2.setNumThreads(1)
    row, spec = task
    rng = random.Random(spec["seed"])
    img = render(spec["src"], row["book"], row["page"])
    paper = paper_of(img)
    if row["task"] == "skew":
        fill = {"paper": paper, "black": (12,) * 3, "white": (255,) * 3}[row["backdrop"]]
        img = rotate(img, row["angle"] - spec["native"], fill, expand=row["backdrop"] != "paper")
    elif row["task"] == "fold" and row["label"]:
        other = render(spec["src"], row["book"], row["page"] + 1)
        img = add_fold(img, other, row["corner"], row["leg"], spec["theta"], row["backdrop"],
                       row["kind"] == "fold_front", rng)
    elif row["kind"] == "border":
        img = add_border(img, rng)
    elif row["kind"] == "crooked_on_bed":
        img = rotate(img, row["angle"], (12,) * 3, expand=True)
    return cv2.imwrite(str(STAGING / "images" / row["file"]), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def plan(pool):
    """List every image to write, as (manifest row, private spec)."""
    tasks = []
    rng = random.Random(SEED)

    def add(task, split, label, kind, src, book, page, native=0.0, theta=45.0, **extra):
        row = dict.fromkeys(FIELDS, "") | {"task": task, "split": split, "label": label, "kind": kind,
                                           "book": book, "page": page} | extra
        row["file"] = f"{task}_{split}_{label}_{kind}_{len(tasks):05d}.jpg"
        tasks.append((row, {"src": src, "native": native, "theta": theta, "seed": rng.randrange(2**31)}))

    with open(LABELS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            add("blank", split_of(r["book"]), int(r["label"].startswith("blank")), r["label"],
                r["src"], r["book"], int(r["page"]))

    for split in ("dev", "test"):
        pages = pool[split]
        for i in range(N_PER_SPLIT):
            for label, angles in ((1, SKEW_BAD), (0, SKEW_OK)):
                src, book, page, native = rng.choice(pages)
                add("skew", split, label, "rotated" if label else "straight", src, book, page, native,
                    angle=angles[i % len(angles)] * rng.choice((-1, 1)),
                    backdrop=rng.choice(("paper", "black", "white")))
            src, book, page, native = rng.choice(pages)
            add("fold", split, 1, "fold_front" if i % 4 else "fold_behind", src, book, page,
                theta=rng.uniform(32, 58), corner=("top-left", "top-right", "bottom-left", "bottom-right")[i // 4 % 4],
                leg=round(rng.uniform(0.07, 0.22), 3), backdrop=rng.choice(("black", "grey", "white", "next_page")))
            src, book, page, native = rng.choice(pages)
            kind = ("plain", "plain", "border", "crooked_on_bed")[i % 4]
            add("fold", split, 0, kind, src, book, page,
                angle=round(rng.uniform(0.5, 3) * rng.choice((-1, 1)), 2) if kind == "crooked_on_bed" else "")
        for src, book, page, _ in pages:  # every clean page is also a "not blank" example
            add("blank", split, 0, "full_page", src, book, page)
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    books = [p for d in ("_base_src", "_illus_src") for p in sorted((DATA / d).glob("*.pdf"))]
    shutil.rmtree(STAGING, ignore_errors=True)
    (STAGING / "images").mkdir(parents=True)
    pool = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as ex:
        for found in ex.map(candidates, books):
            for c in found:
                pool[split_of(c[1])].append(c)
        print("clean base pages:", {s: len(v) for s, v in pool.items()},
              "books:", {s: len({c[1] for c in v}) for s, v in pool.items()})
        tasks = plan(pool)
        if not all(ex.map(make, tasks, chunksize=4)):
            raise SystemExit("some images could not be written; the old golden set is unchanged")
    with open(STAGING / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(r for r, _ in tasks)
    shutil.rmtree(OUT, ignore_errors=True)
    STAGING.rename(OUT)
    for k, n in sorted(Counter((r["task"], r["split"], r["label"], r["kind"]) for r, _ in tasks).items()):
        print("  ", *k, n)
    print(f"{len(tasks)} images -> {OUT}")


if __name__ == "__main__":
    main()
