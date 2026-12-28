"""Sensor noise on the external image: k = 1-10 motion blur, 11-20 gaussian blur, 21-30 zoom blur, 31-40 fog, 41-50
glass blur, ten levels each, numbered as in LIBERO-plus (github.com/sylvestf/LIBERO-plus) and applied to the 320 x
240 image, whose pixel scale is close to that of the 256 x 256 images corrupted by LIBERO-plus.

Gaussian blur, zoom blur, fog and glass blur are adapted from ImageNet-C (Hendrycks and Dietterich,
github.com/hendrycks/robustness, Apache License 2.0). Changes: ten levels instead of five; the crop of the zoom blur is
rectangular; the fog pattern is generated at 256 x 256 and resized; motion blur is a one-sided Gaussian line kernel at a
random angle instead of the Wand blur, which needs ImageMagick; the pixel shuffle of the glass blur copies every pixel
from a random neighbour at once instead of sequentially.
"""
from __future__ import annotations

import numpy as np

KINDS = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")
WORK = (320, 240)


def apply(img, k, rng=None):
    """img [H, W, 3] uint8 RGB (any size: processed at 320 x 240, returned at its own size); k = 1..50."""
    from PIL import Image
    rng = np.random.default_rng() if rng is None else rng
    kind, severity = divmod(int(k) - 1, 10)
    h, w = img.shape[:2]
    small = np.asarray(Image.fromarray(img).resize(WORK, Image.BILINEAR))
    out = (motion_blur, gaussian_blur, zoom_blur, fog, glass_blur)[kind](small, severity + 1, rng)
    out = np.clip(out, 0, 255).astype(np.uint8)          # as LIBERO-plus: floats cut to integers
    return np.asarray(Image.fromarray(out).resize((w, h), Image.BILINEAR))


def motion_blur(x, severity, rng):
    radius, sigma = [(10, 3), (12, 4), (15, 5), (15, 6.5), (15, 8), (15, 10), (15, 12), (17, 13.5), (20, 15),
                     (22, 17)][severity - 1]
    angle = rng.uniform(-45, 45)
    t = np.arange(radius + 1, dtype=np.float64)
    weight = np.exp(-t ** 2 / (2 * sigma ** 2))
    weight /= weight.sum()
    dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    x = np.asarray(x, np.float64)
    out = np.zeros_like(x)
    h, w = x.shape[:2]
    for ti, wi in zip(t, weight):
        sx, sy = int(round(ti * dx)), int(round(ti * dy))
        shifted = np.roll(np.roll(x, sy, axis=0), sx, axis=1)
        # edges repeat the border, as a blur does at the edge of the image
        if sy > 0:
            shifted[:sy] = x[:1]
        elif sy < 0:
            shifted[sy:] = x[-1:]
        if sx > 0:
            shifted[:, :sx] = x[:, :1]
        elif sx < 0:
            shifted[:, sx:] = x[:, -1:]
        out += wi * shifted
    return out


def gaussian_blur(x, severity, rng=None):
    from skimage.filters import gaussian
    c = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10][severity - 1]
    x = gaussian(np.array(x) / 255., sigma=c, channel_axis=-1)
    return np.clip(x, 0, 1) * 255


def clipped_zoom(img, zoom_factor):
    from scipy.ndimage import zoom as scizoom
    h, w = img.shape[:2]
    ch, cw = int(np.ceil(h / float(zoom_factor))), int(np.ceil(w / float(zoom_factor)))
    top, left = (h - ch) // 2, (w - cw) // 2
    img = scizoom(img[top:top + ch, left:left + cw], (zoom_factor, zoom_factor, 1), order=1)
    trim_top, trim_left = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[trim_top:trim_top + h, trim_left:trim_left + w]


def zoom_blur(x, severity, rng=None):
    c = [np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01), np.arange(1, 1.21, 0.02), np.arange(1, 1.26, 0.02),
         np.arange(1, 1.31, 0.03), np.arange(1, 1.36, 0.01), np.arange(1, 1.41, 0.01), np.arange(1, 1.46, 0.02),
         np.arange(1, 1.51, 0.02), np.arange(1, 1.56, 0.03)][severity - 1]
    x = (np.array(x) / 255.).astype(np.float32)
    out = np.zeros_like(x)
    for zoom_factor in c:
        out += clipped_zoom(x, zoom_factor)
    x = (x + out) / (len(c) + 1)
    return np.clip(x, 0, 1) * 255


def plasma_fractal(rng, mapsize=256, wibbledecay=3):
    """Diamond-square height map, side mapsize (a power of two), values in [0, 1] (LIBERO-plus / ImageNet-C)."""
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        size = maparray.shape[0]
        drgrid = maparray[stepsize // 2:size:stepsize, stepsize // 2:size:stepsize]
        ulgrid = maparray[0:size:stepsize, 0:size:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        maparray[0:size:stepsize, stepsize // 2:size:stepsize] = wibbledmean(ldrsum + lulsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        maparray[stepsize // 2:size:stepsize, 0:size:stepsize] = wibbledmean(tdrsum + tulsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def fog(x, severity, rng):
    import cv2
    c = [(0.5, 3), (1.0, 2.8), (1.5, 2.5), (2.0, 2.2), (2.5, 2.0), (3.0, 1.8), (3.5, 1.6), (4.0, 1.5), (4.5, 1.4),
         (5.0, 1.3)][severity - 1]
    x = np.array(x) / 255.
    max_val = x.max()
    h, w = x.shape[:2]
    cloud = plasma_fractal(rng, wibbledecay=c[1])
    cloud = cv2.resize(cloud, (w, h), interpolation=cv2.INTER_LINEAR)
    x += c[0] * cloud[..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def glass_blur(x, severity, rng):
    from skimage.filters import gaussian
    sigma, delta, iterations = [(0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2), (1.3, 3, 2),
                                (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1)][severity - 1]
    x = np.uint8(gaussian(np.array(x) / 255., sigma=sigma, channel_axis=-1) * 255)
    h, w = x.shape[:2]
    rows, cols = np.mgrid[delta:h - delta, delta:w - delta]
    for _ in range(iterations):
        shifts = rng.integers(-delta, delta, size=(2,) + rows.shape)
        x[rows, cols] = x[rows + shifts[1], cols + shifts[0]]
    return np.clip(gaussian(x / 255., sigma=sigma, channel_axis=-1), 0, 1) * 255
