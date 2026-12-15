"""Subtitle-safe shared global registration for two consecutive frames."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

CENTER = np.array([959.5, 539.5])
SAFE = np.array([40, 54, 1880, 810])  # exclusive upper bounds
IDENTITY = np.array([0.0, 0.0, 1.0])


def translation(lq, hq):
    """Full resolution phase estimate, using an even optimal DFT size."""

    def features(rgb):
        gray = cv2.cvtColor(rgb[72:792, 60:-60], cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (0, 0), 2)

    a, b = features(lq), features(hq)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    if not np.isfinite([dx, dy, response]).all() or response < 0.1 or max(abs(dx), abs(dy)) > 8:
        return (0.0, 0.0), 0.0
    return (dx, dy), response


def active(gray):
    """Find contiguous near-black outer bars. A dark/blank shot is inconclusive."""

    def edges(peak):
        idx = np.flatnonzero(peak > 1024)
        if len(idx) < len(peak) * 0.55:
            return 0, len(peak)
        return int(idx[0]), int(idx[-1] + 1)

    top, bottom = edges(gray[:, 40:-40].max(axis=1))
    left, right = edges(gray[54:810].max(axis=0))
    return np.array([left, top, right, bottom])


def common(boxes):
    return np.r_[np.max(np.array(boxes)[:, :2], axis=0), np.min(np.array(boxes)[:, 2:], axis=0)]


def matrix(params, xy=(0, 0)):
    dx, dy, scale = params
    offset = CENTER * (1 - scale) + [dx, dy] + np.array(xy) * scale
    return np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])


def bounds(lbox, hbox, params):
    """Keep cubic support inside the safe region on both source grids."""
    h = (hbox.reshape(2, 2) + [[2, 2], [-2, -2]] - CENTER - params[:2]) / params[2] + CENTER
    return common([lbox, np.r_[np.ceil(h[0]), np.floor(h[1])].astype(int)])


def plausible(params):
    return (
        np.isfinite(params).all() and np.max(np.abs(params[:2])) <= 8 and abs(params[2] - 1) <= 0.01
    )


@dataclass
class Fit:
    params: np.ndarray
    box: np.ndarray
    response: float
    method: str
    before: float
    after: float


class Registration:
    """Validate small global corrections across both frames; never warp local details."""

    def __init__(self):
        self.history = deque(maxlen=5)

    def fit(self, lq, hq, part, pts):
        left, right = [[cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in pair] for pair in (lq, hq)]
        lbox, hbox = [common([SAFE, active(pair[0]), active(pair[1])]) for pair in (left, right)]
        x, y, x1, y1 = common([lbox, hbox])
        w, h = (x1 - x) // 2, (y1 - y) // 2
        if w < 100 or h < 100:
            raise ValueError("Insufficient common active area")
        # Estimate on a half-size high-pass image. The local origin is the
        # center of the first 2x2 cell in full-resolution pixel coordinates.
        origin = np.array([x + 0.5, y + 0.5])
        center = (CENTER - origin) / 2

        def feature(gray):
            g = cv2.resize(gray[y : y + 2 * h, x : x + 2 * w], (w, h), interpolation=cv2.INTER_AREA)
            g = g.astype(np.float32) / 65535
            return g - cv2.GaussianBlur(g, (0, 0), 2.0)

        a, b = [[feature(g) for g in pair] for pair in (left, right)]

        def residual(params):
            scale = params[2]
            tx, ty = params[:2] / 2 + center * (1 - scale)
            mat = np.float32([[scale, 0, tx], [0, scale, ty]])
            errors = []
            for u, v in zip(a, b):
                aligned = cv2.warpAffine(
                    v, mat, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
                errors.append(float(np.mean(np.abs((aligned - u)[12:-12, 12:-12]))))
            return np.array(errors)

        before = residual(IDENTITY)
        best, error, method = IDENTITY, before, "identity"

        def consider(params, name, tolerance=0.0):
            nonlocal best, error, method
            if not plausible(params):
                return
            r = residual(params)
            if (
                r.mean() < error.mean() * (1 + tolerance)
                and r.mean() < before.mean() * 0.99
                and np.all(r <= before * 1.02 + 1e-5)
            ):
                best, error, method = params, r, name

        index = int(np.argmax([cv2.meanStdDev(g)[1].item() for g in a]))
        shift, response = translation(lq[index], hq[index])
        if response:
            phase = np.array([*shift, 1.0])
            consider(phase, "phase")
            init = np.float32([[1, 0, shift[0] / 2], [0, 1, shift[1] / 2]])
            try:
                cc, affine = cv2.findTransformECC(
                    a[index],
                    b[index],
                    init,
                    cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 1e-5),
                    None,
                    3,
                )
                linear = affine[:, :2]
                scale = float(np.trace(linear) * 0.5)
                # Discard rotation, shear and nonuniform scaling.
                if cc >= 0.65 and np.max(np.abs(linear - np.eye(2) * scale)) < 0.002:
                    delta = 2 * (linear @ center + affine[:, 2] - center)
                    consider(np.r_[delta, scale], "ecc")
            except cv2.error:
                pass  # ECC may not converge on fades and flat colors.
        if self.history and (part != self.history[-1][0] or pts - self.history[-1][1] > 2_000_000):
            self.history.clear()
        recent = [v for p, t, v in self.history if p == part and 0 <= pts - t <= 2_000_000]
        if method != "identity":
            self.history.append((part, pts, best))
        if len(recent) >= 2:
            consider(np.median([*recent, best], axis=0), "median", 0.005)
        return Fit(
            best,
            bounds(lbox, hbox, best),
            float(response),
            method,
            float(before.mean()),
            float(error.mean()),
        )
