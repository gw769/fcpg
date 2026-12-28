"""One image pair per group of the evaluation (items of sim/exam.py, at their initial configuration): the wrist and the
external image as received by the system (in the group image_noise with the corruption of the external image).

  MUJOCO_GL=egl python scripts/sim_exam_sheet.py OUT.png [--index 0] [--category nominal --count 4]
(--category: COUNT items of this group (sim/names.py) from INDEX on, instead of one item per group)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import exam, names, tasks  # noqa: E402
from sim.env import SimEnv  # noqa: E402
from sim.noise import apply  # noqa: E402


def items(category, index, count):
    """COUNT items from INDEX on, without those that do not exist: some scenes have no mirrored counterpart."""
    while count:
        try:
            item = exam.item(category, index)
        except RuntimeError as why:
            print(f"{names.standard(category)} {index} left out: {why}")
        else:
            yield index, item
            count -= 1
        index += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--category", default=None, type=names.group, metavar="GROUP")
    ap.add_argument("--count", type=int, default=4)
    args = ap.parse_args()
    tiles = []
    groups = [(c, 1) for c in exam.CATEGORIES] if args.category is None else [(args.category, args.count)]
    for c, index, it in ((c, *found) for c, count in groups for found in items(c, args.index, count)):
        env = SimEnv(it["scene"])
        env.reset(it["run"]["start"] if it["run"]["start"] is not None else tasks.HOME, settle_s=0.3)
        wrist, column = env.render("wrist"), env.render("column")
        env.close()
        if it["run"]["noise"]:
            column = apply(column, it["run"]["noise"], np.random.default_rng(0))
        label = f"{names.standard(c)} {index}" + (f" ({it['run']['task']})" if c == "language" else "")
        for img, view in ((wrist, "wrist"), (column, "column")):
            im = Image.fromarray(img).resize((320, 240))
            ImageDraw.Draw(im).text((4, 4), f"{label} {view}", fill=(255, 255, 0))
            tiles.append(im)
    sheet = Image.new("RGB", (640 * 2, 240 * ((len(tiles) + 3) // 4)))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 4) * 320, (i // 4) * 240))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)


if __name__ == "__main__":
    main()
