"""
Compare checkpoints on recall (pages with an object) and false flags (clean pages).

  test bad / test good   synthetic test split, held-out books
  holdout                real phone photos of objects on pages, all bad
  val                    the split to choose a threshold on

Usage:
  python compare_checkpoints.py old.pt new.pt [--thresholds 0.5 0.6 0.7]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models

from train_classifier import DATA, HOLDOUT_BAD, device, eval_tf


@torch.no_grad()
def score(model, bad_idx, folder):
    ds = datasets.ImageFolder(folder, transform=eval_tf)
    probs = [torch.softmax(model(x.to(device)).float(), 1)[:, bad_idx].cpu()
             for x, _ in DataLoader(ds, batch_size=32, num_workers=6)]
    return torch.cat(probs).numpy(), np.array([ds.classes[y] == "bad" for y in ds.targets])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", type=Path)
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = ap.parse_args()
    for path in args.ckpts:
        ck = torch.load(path, map_location=device)
        model = models.efficientnet_v2_s()
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        bad_idx = ck["classes"].index("bad")
        sets = {n: score(model, bad_idx, f) for n, f in
                (("val", DATA / "val"), ("test", DATA / "test"), ("holdout", HOLDOUT_BAD.parent))}
        print(f"\n{path.name}  (stored threshold {ck['threshold']:.2f})")
        print("  thr | val recall  false | test recall  false | holdout")
        for t in sorted({*args.thresholds, round(ck["threshold"], 2)}):
            cells = []
            for n in ("val", "test"):
                p, bad = sets[n]
                cells.append(f"{(p[bad] >= t).mean():.4f}  {(p[~bad] >= t).sum():4d}/{(~bad).sum()}")
            p, _ = sets["holdout"]
            print(f" {t:.2f} | " + " | ".join(cells) + f" | {(p >= t).sum()}/{len(p)}")


if __name__ == "__main__":
    main()
