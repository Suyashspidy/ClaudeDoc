"""
Score the app's blank, skew and folded-corner detectors on the golden set.

Usage:
  python pipeline/eval_golden_set.py --split dev            # while tuning
  python pipeline/eval_golden_set.py --split test           # to report
  python pipeline/eval_golden_set.py --split dev --errors   # also list wrong pages
"""
import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "backend"), str(REPO)]
GOLDEN = REPO / "Data" / "_golden"


def run(row):
    from app.detectors.blank_page import BlankPageDetector
    from app.detectors.folded_page import FoldedPageDetector
    from app.detectors.skew import SkewDetector
    cv2.setNumThreads(1)
    det = {"blank": BlankPageDetector, "skew": SkewDetector, "fold": FoldedPageDetector}[row["task"]]()
    issues = det.detect(cv2.imread(str(GOLDEN / "images" / row["file"])), 1)
    if row["task"] == "fold" and row["label"] == "1":  # the right corner, not just any corner
        issues = [i for i in issues if i.location == row["corner"]]
    return bool(issues), "; ".join(i.description for i in issues)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--errors", action="store_true")
    args = ap.parse_args()
    with open(GOLDEN / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    with ProcessPoolExecutor(12) as ex:
        results = list(ex.map(run, rows, chunksize=8))
    groups = defaultdict(lambda: [0, 0])
    for r, (hit, text) in zip(rows, results):
        bad = r["label"] == "1"
        keys = [(r["task"], bad, "ALL"), (r["task"], bad, r["kind"])]
        if r["backdrop"] and bad:
            keys.append((r["task"], bad, f"backdrop {r['backdrop']}"))
        if r["task"] == "skew":
            keys.append((r["task"], bad, f"angle {abs(float(r['angle'])):4.1f}"))
        for k in keys:
            groups[k][0] += hit
            groups[k][1] += 1
        if args.errors and hit != bad:
            print("WRONG", r["file"], r["angle"], r["leg"], r["backdrop"], r["book"], r["page"], text)
    for (task, bad, kind), (hit, n) in sorted(groups.items(), key=lambda g: (g[0][0], not g[0][1], g[0][2])):
        print(f"{task:6s} {'caught     ' if bad else 'false flags'} {kind:22s} {hit:4d}/{n:<4d} {hit / n:6.1%}")


if __name__ == "__main__":
    main()
