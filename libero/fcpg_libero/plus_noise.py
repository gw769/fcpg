"""LIBERO-plus's sensor noise for a picture that is wider than high.

LIBERO-plus draws its noise into pictures of 256 x 256. Ours have 640 x 480, where the same noise would be much finer,
and go to the networks as 320 x 240: so that small picture gets the noise, with LIBERO-plus's own functions and
strengths. Two of its helpers take every picture for a square and are replaced: the crop of the zoom blur and the size
of the fog's cloud. LIBERO-plus has to be installed in place of LIBERO; nothing of it is contained here."""
import json
from pathlib import Path

import cv2
import numpy as np


def crop_and_enlarge(picture, factor):
    from scipy.ndimage import zoom
    size = picture.shape[:2]
    small = [int(np.ceil(n / float(factor))) for n in size]
    y, x = ((n - m) // 2 for n, m in zip(size, small))
    big = zoom(picture[y:y + small[0], x:x + small[1]], (factor, factor, 1), order=1)
    y, x = ((m - n) // 2 for n, m in zip(size, big.shape))
    return big[y:y + size[0], x:x + size[1]]


def add_noise(picture, k):
    """k is LIBERO-plus's number: 1-10 motion blur, 11-20 Gaussian blur, 21-30 zoom blur, 31-40 fog, 41-50 glass blur,
    each from weak to strong"""
    from libero.libero.envs import env_wrapper as plus
    from PIL import Image
    kind, strength = divmod(k - 1, 10)
    if not hasattr(plus, "square_cloud"):
        plus.square_cloud = plus.plasma_fractal
    plus.plasma_fractal = lambda **how: cv2.resize(plus.square_cloud(**how), picture.shape[1::-1],
        interpolation=cv2.INTER_LINEAR)
    plus.clipped_zoom = crop_and_enlarge
    draw = (plus.motion_blur, plus.gaussian_blur, plus.zoom_blur, plus.fog, plus.glass_blur)[kind]
    given = Image.fromarray(picture) if kind == 0 else picture
    return np.asarray(draw(given, severity=strength + 1)).astype(np.uint8)


def kinds_of_change():
    """{(suite, name of the task): what was changed}, from LIBERO-plus's own list"""
    from libero.libero import benchmark
    table = json.loads((Path(benchmark.__file__).parent / "task_classification.json").read_text())
    return {(suite, r["name"]): r["category"] for suite, rows in table.items() for r in rows}
