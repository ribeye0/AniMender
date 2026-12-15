"""Native LR sampling with one subpixel transform of the reference patch."""

import cv2
import numpy as np

SIDES = {360: 64, 540: 96, 720: 128, 1080: 192}


def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def viewport(frame):
    """Mask outer bars, logos and the usual burned-in subtitle band."""
    y = gray(frame)
    h, w = y.shape
    xs = np.flatnonzero(y.max(0) > 2048)
    ys = np.flatnonzero(y.max(1) > 2048)
    if not xs.size or not ys.size:
        return (0, 0, 0, 0)
    return (
        max(round(0.04 * w), int(xs[0]) + 3),
        max(round(0.085 * h), int(ys[0]) + 3),
        min(round(0.96 * w), int(xs[-1]) - 3),
        min(round(0.73 * h), int(ys[-1]) - 3),
    )


def register(left, right):
    """Fit LQ to HQ in pixel-center coordinates, constrained to small uniform scale."""
    h, w = left.shape[:2]
    if h not in SIDES or w * 9 != h * 16 or right.shape[:2] != (1080, 1920):
        raise ValueError("invalid pair geometry")

    def high(a):
        f = (
            cv2.resize(gray(a), (640, 360), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            / 65535
        )
        f = f[36:252, 32:608]
        return f - cv2.GaussianBlur(f, (0, 0), 1.5)

    a, b = map(high, (left, right))

    def affine(dx, dy, s):
        return np.float32([[s, 0, dx + 287.5 * (1 - s)], [0, s, dy + 143.5 * (1 - s)]])

    def residual(m):
        warped = cv2.warpAffine(
            b, m, a.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        return float(np.abs(a - warped)[8:-8, 8:-8].mean())

    best = (0.0, 0.0, 1.0)
    before = after = residual(affine(*best))
    (x, y), response = cv2.phaseCorrelate(
        a.copy(), b.copy(), cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    )
    if (
        np.isfinite([x, y, response]).all()
        and response > 0.08
        and max(abs(x), abs(y)) < 4
    ):
        choices = [(x, y, 1.0)]
        try:
            cc, m = cv2.findTransformECC(
                a,
                b,
                affine(x, y, 1.0),
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 8, 1e-5),
                None,
                3,
            )
            s = float(np.trace(m[:, :2]) / 2)
            shift = (m[:, :2] - np.eye(2)) @ [287.5, 143.5] + m[:, 2]
            if (
                cc > 0.65
                and abs(s - 1) < 0.01
                and np.max(np.abs(m[:, :2] - s * np.eye(2))) < 0.002
            ):
                choices.append((*shift, s))
        except cv2.error:
            pass
        for p in choices:
            err = residual(affine(*p))
            if err < min(after, before * 0.99) and max(abs(p[0]), abs(p[1])) < 8 / 3:
                after = err
                best = p
    return dict(
        dx=float(best[0] * 3),
        dy=float(best[1] * 3),
        scale=float(best[2]),
        before=before,
        after=after,
    )


def project(xy, fit):
    return (np.asarray(xy) - [959.5, 539.5]) * fit["scale"] + [
        959.5 + fit["dx"],
        539.5 + fit["dy"],
    ]


def reference(a, xy, fit):
    pos = project(xy, fit)
    s = fit["scale"]
    if np.any(pos < 2) or np.any(pos + s * 191 > np.array([1917, 1077])):
        raise ValueError("unsafe crop")
    if s == 1 and (pos == np.rint(pos)).all():
        x, y = pos.astype(int)
        return a[y : y + 192, x : x + 192]
    return cv2.warpAffine(
        a,
        np.float32([[s, 0, pos[0]], [0, s, pos[1]]]),
        (192, 192),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
    )


def inspect_pair(lr, hr):
    """Residual masks catch unmatched overlays, lettering and local redraws."""
    n = lr[0].shape[0]
    a, b = [
        np.stack(
            [cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA) for f in pair]
        ).astype(np.float32)
        / 65535
        for pair in (lr, hr)
    ]
    diff = np.max(np.abs(a - b), axis=-1)
    ma = float(diff.mean())
    # Large differences on connected, thin strokes are unsafe even at low MAE.
    blobs = max(
        float(cv2.boxFilter((f > 0.18).astype(np.float32), -1, (9, 9)).max())
        for f in diff
    )
    change = [float(np.abs(f[0] - f[1]).mean()) for f in (a, b)]
    if (
        ma > 0.045
        or blobs > 0.24
        or max(change) > 0.125
        or abs(change[0] - change[1]) > 0.025
    ):
        return None
    return dict(
        mae=ma,
        local=blobs,
        change=change,
        color=[float(x) for x in (a - b).mean((0, 1, 2))],
    )


def extract(frames, rng, trials=18):
    """Choose a common field of view. Never resample compressed input patches."""
    hq = frames[0]
    views = {k: p for k, p in frames.items() if k}
    fits = {s: register(v[0], hq[0]) for s, v in views.items()}
    anchor = 1080 if 1080 in fits else 540
    fit = fits[anchor]
    boxes = {
        k: np.array([viewport(f) for f in pair]) * 1080 / (k or 1080)
        for k, pair in frames.items()
    }
    boxes = np.concatenate(list(boxes.values()))
    lo = np.ceil((boxes[:, :2].max(0) + 16) / 6).astype(int)
    hi = np.floor((boxes[:, 2:].min(0) - 208) / 6).astype(int)
    if np.any(lo > hi):
        return None
    best = None
    flat = rng.random() < 0.15
    for _ in range(trials):
        xy = rng.integers(lo, hi + 1) * 6
        target = [reference(f, xy, fit) for f in hq]
        y = gray(target[0])
        if y.std() < 450 or y.mean() < 1300 or y.mean() > 64500:
            continue
        crops = {"hq": np.stack(target)}
        info = {
            "xy": xy.tolist(),
            "fits": fits,
            "views": {},
            "flat": flat,
            "valid_box": [*(lo * 6).tolist(), *(hi * 6).tolist()],
        }
        center = project(xy + 95.5, fit)
        for s, pair in views.items():
            v = fits[s]
            n = SIDES[s]
            loc = (center - project([959.5, 539.5], v)) / v["scale"] + [960, 540]
            x, u = np.rint(loc * s / 1080 - n / 2).astype(int)
            crop = [f[u : u + n, x : x + n] for f in pair]
            if any(f.shape != (n, n, 3) for f in crop):
                break
            # Compare on each native sampling grid to account for rounding.
            ref = (
                target
                if s == anchor
                else [reference(f, np.r_[x, u] * 1080 / s, v) for f in hq]
            )
            qa = inspect_pair(crop, ref)
            if qa is None:
                break
            crops["p" + str(s)] = np.stack(crop)
            info["views"][s] = dict(x=int(x), y=int(u), **qa)
        else:
            strength = float(
                cv2.mean(cv2.absdiff(y, cv2.GaussianBlur(y, (5, 5), 1.2)))[0]
            )
            info["edge"] = strength
            if best is None or (strength < best[0] if flat else strength > best[0]):
                best = (strength, crops, info)
            if (flat and strength < 90) or (not flat and strength > 240):
                break
    return best[1:] if best else None
