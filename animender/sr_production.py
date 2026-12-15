"""Matched vector rasterizations for the P12.1 production-resize experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import dataset
from .sr_data import check_space, commit
from .sr_qa import require

ROOT = Path("data/patches/p12-production")
N = 40000
BLOCK = 1000
NATIVE = (64, 72, 80)
TRAIN_FILTERS = (cv2.INTER_LINEAR, cv2.INTER_CUBIC)
HELD_FILTER = cv2.INTER_LANCZOS4
DTYPE = np.dtype(
    [
        ("direct", "u1", (96, 96, 3)),
        ("stretch", "u1", (96, 96, 3)),
        ("hq", "u1", (192, 192, 3)),
        ("side", "u1"),
        ("kernel", "u1"),
        ("quality", "u1"),
        ("text", "u1"),
    ]
)


def scene(index, held=False):
    """Continuous geometry in a common 96-unit viewport with a 12-unit guard."""
    rng = np.random.default_rng([1201, int(held), index])
    bg = rng.uniform(40, 245, 3)
    ramp = rng.uniform(-42, 42, 3)
    ink = rng.uniform(8, 70, 3)
    if rng.random() < 0.18:
        ink = rng.uniform(210, 255, 3)
    polygons = []
    t = np.linspace(0, 1, 80)[:, None]
    basis = np.hstack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3])
    mode = index % 4
    angle = rng.uniform(-1.56, 1.56)
    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    for j in range([3, 7, 4, 2][mode]):
        knots = np.array([[-65, 0], [-24, 0], [24, 0], [65, 0]], dtype=float)
        knots[:, 1] = (
            rng.uniform(-24, 24, 4)
            if mode != 1
            else np.array([0, 20, -18, 3]) + rng.uniform(-4, 4, 4)
        )
        knots[:, 1] += rng.uniform(-27, 27) if mode != 1 else 6 * (j - 3)
        curve = (basis @ knots) @ rot + 48
        if mode == 2:
            polygons.append(
                (
                    np.vstack([curve, curve[-1] + [0, 150], curve[0] + [0, 150]]),
                    rng.uniform(50, 242, 3),
                )
            )
        tangent = np.gradient(curve, axis=0)
        normal = (
            tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1, keepdims=True)
        )
        width = rng.uniform(0.45, 2.7) if mode != 3 else rng.uniform(0.42, 1.1)
        if mode == 1:
            width *= np.sin(np.pi * t) ** 0.6
        ofs = normal * width / 2
        polygons.append((np.vstack([curve + ofs, (curve - ofs)[::-1]]), ink))
    return dict(
        bg=bg,
        ramp=ramp,
        polygons=polygons,
        text=(f"{index % 100:02}" + ("XZ" if held else "AB"))
        if rng.random() < 0.33
        else "",
        anchor=rng.integers([21, 40], [40, 72], 2),
        quality=int(rng.choice([0, 78, 86, 94])),
        side=int(rng.choice(NATIVE)),
        kernel=HELD_FILTER if held else int(rng.choice(TRAIN_FILTERS)),
    )


def raster(spec, side, dx=0.0):
    # Independent supersampling of the same paths at each requested pixel grid.
    n = side * 5
    scale = n / 120
    row = spec["bg"] + ((np.arange(n)[:, None] + 0.5) / n - 0.5) * spec["ramp"]
    img = np.broadcast_to(np.clip(row, 0, 255).astype(np.uint8), (n, n, 3)).copy()
    for polygon, color in spec["polygons"]:
        path = np.rint(((polygon + [12 + dx, 12]) * scale - 0.5) * 16).astype(np.int32)
        cv2.fillPoly(img, [path], tuple(map(float, color)), shift=4)
    return cv2.resize(img, (side * 5 // 4,) * 2, interpolation=cv2.INTER_AREA)


def overlay(spec, side):
    # Keep the text layer on the final grid. It never passes through the first resize.
    mask = np.zeros((side * 4, side * 4), np.uint8)
    k = 4 * side / 96
    cv2.putText(
        mask,
        spec["text"],
        tuple(np.rint(spec["anchor"] * k).astype(int)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36 * k,
        255,
        round(0.78 * k),
        cv2.LINE_AA,
    )
    mask = cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA)
    return mask


def paint(frame, mask):
    alpha = mask[:, :, None].astype(np.uint16)
    return ((frame * (255 - alpha) + alpha * 248 + 127) // 255).astype(np.uint8)


def compress(a, q):
    if not q:
        return a
    ok, jpeg = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    require(ok, "JPEG encoding failed")
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def render(spec, dx=0.0):
    def crop(a, n):
        border = n // 8
        return a[border : border + n, border : border + n].copy()

    target = crop(raster(spec, 192, dx), 192)
    direct = crop(raster(spec, 96, dx), 96)
    small = raster(spec, spec["side"], dx)
    stretch = crop(cv2.resize(small, (120, 120), interpolation=spec["kernel"]), 96)
    if spec["text"]:
        mask = overlay(spec, 96)
        direct, stretch = paint(direct, mask), paint(stretch, mask)
        target = paint(target, overlay(spec, 192))
    q = spec["quality"]
    return compress(direct, q), compress(stretch, q), target


def example(i):
    spec = scene(i)
    return (
        *render(spec),
        spec["side"],
        spec["kernel"],
        spec["quality"],
        bool(spec["text"]),
    )


def version():
    return dict(
        source=dataset.filehash(Path(__file__)),
        numpy=np.__version__,
        opencv=cv2.__version__,
        block=BLOCK,
        count=N,
    )


def make_block(j):
    cv2.setNumThreads(1)
    path = ROOT / f"{j:03}.npy"
    meta = path.with_suffix(".json")
    if not meta.exists():
        require(not (ROOT / "seal.json").exists(), "missing sealed block")
        check_space(ROOT, BLOCK * DTYPE.itemsize * 2)
        a = np.empty(BLOCK, dtype=DTYPE)
        for k in range(BLOCK):
            a[k] = example(j * BLOCK + k)
        commit(path, a, BLOCK)
        dataset.atomic(
            meta, dict(block=j, sha256=dataset.filehash(path), version=version())
        )
    info = dataset.read(meta)
    require(
        info["block"] == j
        and info["version"] == version()
        and info["sha256"] == dataset.filehash(path),
        "changed block",
    )
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    require(arr.dtype == DTYPE and len(arr) == BLOCK, "bad format")
    for k in (0, 371, 999):
        expected = np.array(example(j * BLOCK + k), dtype=DTYPE)
        require(arr[k].tobytes() == expected.tobytes(), "mismatched scene")
    require(
        np.all(np.any(arr["direct"] != arr["stretch"], axis=(1, 2, 3))),
        "empty treatment",
    )
    return info


def verify(digest):
    doc = dataset.read(ROOT / "seal.json")
    require(
        doc["digest"] == digest == dataset.digest(doc["blocks"])
        and len(doc["blocks"]) == N // BLOCK,
        "wrong synthetic seal",
    )
    arrays = []
    for i, entry in enumerate(doc["blocks"]):
        path = ROOT / f"{i:03}.npy"
        require(
            entry["block"] == i
            and entry["version"] == version()
            and dataset.filehash(path) == entry["sha256"],
            "bad synthetic block",
        )
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        require(len(arr) == BLOCK and arr.dtype == DTYPE, "bad synthetic records")
        arrays.append(arr)
    return arrays


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    with dataset.lock(ROOT):
        with ProcessPoolExecutor(args.jobs) as pool:
            blocks = []
            for entry in pool.map(make_block, range(N // BLOCK)):
                blocks.append(entry)
                print("verified block", entry["block"], flush=True)
        seal = dict(blocks=blocks, digest=dataset.digest(blocks))
        dest = ROOT / "seal.json"
        if dest.exists():
            require(dataset.read(dest) == seal, "existing seal changed")
        else:
            dataset.atomic(dest, seal)
        print(seal["digest"])
