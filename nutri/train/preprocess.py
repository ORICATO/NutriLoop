"""Image readers shared by the CPU and GPU runners. All boxes use original pixel edges."""

from __future__ import annotations

import math

import cv2
import numpy as np


def detector_view(im, size):
    h, w = im.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x = (size - nw) // 2
    y = (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (scale, x, y)


def project_back(box, m, w, h):
    scale, x, y = m
    return np.clip(
        (np.asarray(box, dtype=np.float64) - [x, y, x, y]) / scale, 0, [w, h, w, h]
    ).tolist()


def augment_det(im, boxes, size, rng, view_probability=0.48, max_degrees=4.5):
    """Warp the four corners with the same transform as the pixels.

    Alternate a full-frame view with contextual table views. The crop is used only
    for training with known labels. At inference, only a predicted table is used.
    """
    h, w = im.shape[:2]
    top = boxes[:, 1:3].min(axis=0)
    bottom = boxes[:, 3:5].max(axis=0)
    zoom = rng.random() < view_probability
    if zoom:
        center = (top + bottom) / 2
        base = max(bottom - top)
        frac = rng.uniform(0.53, 0.93)
    else:
        center = np.array([w, h]) / 2
        base = max(w, h)
        frac = rng.uniform(0.80, 1.0)
    a = rng.uniform(-max_degrees, max_degrees) * np.pi / 180
    rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], dtype=np.float64)
    corners = boxes[:, [1, 2, 3, 2, 3, 4, 1, 4]].reshape(-1, 4, 2).astype(np.float64)
    rotated = (corners - center) @ rotation.T
    gain = min(size * frac / base, (size - 4) / np.max(np.ptp(rotated.reshape(-1, 2), axis=0)))
    xy = rotated * gain
    lo = 2 - xy.min(axis=(0, 1))
    hi = size - 2 - xy.max(axis=(0, 1))
    shift = np.clip(size * (0.5 + rng.uniform(-0.12, 0.12, size=2)), lo, hi)
    matrix = np.column_stack((gain * rotation, shift - rotation @ center * gain))
    dst = cv2.warpAffine(im, matrix, (size, size), borderValue=(114, 114, 114))
    xy += shift
    left, right = xy.min(axis=1), xy.max(axis=1)
    label = np.column_stack(
        (boxes[:, 0], (left + right) / (2 * size), (right - left) / size)
    ).astype("float32")
    if rng.random() < 0.85:
        dst = cv2.LUT(
            dst,
            np.clip(np.arange(256) * rng.uniform(0.8, 1.18) + rng.uniform(-17, 17), 0, 255).astype(
                np.uint8
            ),
        )
    if rng.random() < 0.16:
        dst = cv2.GaussianBlur(dst, (3, 3), 0.65)
    return dst, label


def rec_view(im, rng=None):
    if im is None or not im.size:
        raise ValueError("无效文字裁剪")
    h, w = im.shape[:2]
    if rng is not None:
        if rng.random() < 0.6:
            y, x = rng.integers(0, 3, size=2)
            im = cv2.copyMakeBorder(im, int(y), int(y), int(x), int(x), cv2.BORDER_REPLICATE)
        if rng.random() < 0.15:
            im = cv2.GaussianBlur(im, (3, 3), 0.7)
        if rng.random() < 0.6:
            im = cv2.LUT(
                im,
                np.clip(
                    np.arange(256) * rng.uniform(0.82, 1.15) + rng.uniform(-14, 14), 0, 255
                ).astype(np.uint8),
            )
        w = w * rng.uniform(0.92, 1.08)
    width = max(1, min(320, math.ceil(48 * w / h)))
    img = np.zeros((3, 48, 320), dtype=np.float32)
    img[:, :, :width] = (
        cv2.resize(im, (width, 48)).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
    )
    return img


def crop_text(im, box, pad):
    a, b, c, d = box
    m = max(0, round((d - b) * pad))
    return im[
        max(0, math.floor(b) - m) : math.ceil(d) + m, max(0, math.floor(a) - m) : math.ceil(c) + m
    ]
