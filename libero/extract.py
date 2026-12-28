"""Pictures of recorded episodes -> what the picture coder says about them (NAME.npy and NAME.scale.npy, 0.65 MB for a
moment), which the training programs read.

usage: DINOV3=FOLDER_OF_THE_PICTURE_CODER python extract.py FOLDER [FOLDER ...]

Looks for pictures.npy, uint8 [N, 2, 240, 320, 3], in every ep_* and ov_* folder; a second call does only what is
missing."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fcpg_libero import vision


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    todo = [p for f in args.folders for p in sorted(f.glob("*/pictures.npy"))
        if not (p.parent / f"{vision.NAME}.npy").exists()]
    encoder = vision.Encoder()
    for i, p in enumerate(todo):
        pictures = np.load(p)
        flat = pictures.reshape(-1, *pictures.shape[2:])
        values, scales = zip(*(vision.pack(encoder(flat[a:a + args.batch])) for a in range(0, len(flat), args.batch)))
        for x, end in ((torch.cat(scales), ".scale"), (torch.cat(values), "")):
            np.save(p.parent / f"{vision.NAME}{end}.npy", x.cpu().numpy().reshape(len(pictures), 2, *x.shape[1:]))
        if i % 100 == 0 or i == len(todo) - 1:
            print(f"{i + 1} of {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
