"""Independent synthetic and same-view streaming controls for P9."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from . import dataset
from .sr_data import commit, folder
from .sr_qa import portable, require
from .sr_sources import BASE

SYNTH = np.dtype([(k, "<u2", (2, 96, 96, 3)) for k in ("clean", "jpeg92")])


def reduce_pair(frames):
    return np.stack(
        [cv2.resize(f, (96, 96), interpolation=cv2.INTER_AREA) for f in frames]
    )


def compress(frames):
    out = []
    for frame in frames:
        q = np.rint(frame[:, :, ::-1] / 257).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", q, [cv2.IMWRITE_JPEG_QUALITY, 92])
        require(ok, "jpeg encoding")
        out.append(
            cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.uint16) * 257
        )
    return np.stack(out)


def synthetic(digest):
    doc = portable(folder("pilot").parent, "pilot", digest)
    root = BASE / "controls" / "synthetic"
    entries = []
    with dataset.lock(root):
        for item in doc["files"]:
            row = item["id"]
            d = folder("pilot")
            source = np.load(d / (row + ".npy"), mmap_mode="r", allow_pickle=False)
            ids = np.delete(np.arange(item["n"]), item["excluded"])
            path = root / (row + ".npy")
            if not path.exists() and not (root / "seal.json").exists():
                a = np.empty(len(ids), SYNTH)
                for i, j in enumerate(ids):
                    a["clean"][i] = reduce_pair(source["hq"][j])
                    a["jpeg92"][i] = compress(a["clean"][i])
                commit(path, a, len(ids))
            z = np.load(path, mmap_mode="r", allow_pickle=False)
            require(z.shape == (len(ids),) and z.dtype == SYNTH, "shape")
            for i, j in enumerate(ids):
                clean = reduce_pair(source["hq"][j])
                require(
                    np.array_equal(z["clean"][i], clean)
                    and np.array_equal(z["jpeg92"][i], compress(clean)),
                    "replay",
                )
            entries.append(
                dict(
                    id=row,
                    indices=ids.tolist(),
                    split=item["split"],
                    sha256=dataset.filehash(path),
                )
            )
        result = dict(
            real_parent=digest,
            opencv=cv2.__version__,
            code=dataset.filehash(Path(__file__)),
            files=entries,
        )
        result["digest"] = dataset.digest(result)
        dest = root / "seal.json"
        if dest.exists():
            require(dataset.read(dest) == result, "changed synthetic archive")
        else:
            dataset.atomic(dest, result)
    return result


def streaming_target(buf, r):
    """Map a 1080p stream onto the platform 540p grid. Ignore a two-pixel rim in metrics."""

    def center(v, s):
        return (np.array([v["x"], v["y"]]) + s * 96 / 1080) * 1080 / s

    views = r["views"]
    lo, hi = r["fits"]["540"], r["fits"]["1080"]
    delta = np.array([lo[k] - hi[k] for k in ("dx", "dy")])
    pos = ((center(views["540"], 540) - [960, 540]) * lo["scale"] + delta) / hi[
        "scale"
    ] + [960, 540]
    ratio = lo["scale"] / hi["scale"]
    delta = pos - center(views["1080"], 1080) + 95.5 * (1 - ratio)
    m = np.float32([[ratio, 0, delta[0]], [0, ratio, delta[1]]])
    frames = [
        cv2.warpAffine(
            f,
            m,
            (192, 192),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for f in buf["p1080"]
    ]
    return reduce_pair(frames)


def diagnose(uid):
    root = folder("multi")
    doc = dataset.read(root / (uid + ".json"))
    path = root / (uid + ".npy")
    require(dataset.filehash(path) == doc["sha256"], "changed multi shard")
    buf = np.load(path, mmap_mode="r", allow_pickle=False)
    results = []
    for b, r in zip(buf, doc["records"], strict=True):
        low = streaming_target(b, r)

        def mae(a, b):
            return float(
                np.abs(a[:, 2:-2, 2:-2].astype(np.float32) - b[:, 2:-2, 2:-2]).mean()
                / 65535
            )

        # HQ was sampled once in the 1080p streaming grid. Reuse the same transform.
        ref = streaming_target({"p1080": b["hq"]}, r)
        results.append(
            dict(
                h=r["h"],
                real=mae(b["p540"], ref),
                lowpass=mae(low, ref),
                platform_gap=mae(low, b["p540"]),
                per_scale={s: v["mae"] for s, v in r["views"].items()},
            )
        )
    return dict(
        id=uid, split=doc["metrics"]["split"], source=doc["sha256"], metrics=results
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-digest", required=True)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    if args.preview:
        d = portable(folder("pilot").parent, "pilot", args.pilot_digest)
        ids = {r["id"] for r in d["files"]}
        audit = dataset.read(BASE / "multi-preview.json")
        require(
            ids.intersection(dataset.read(BASE / "selection.json")["stages"]["multi"])
            == {x["uid"] for x in audit},
            "incomplete preview",
        )
        dataset.atomic(
            BASE / "controls" / "streaming.json", [diagnose(x["uid"]) for x in audit]
        )
    else:
        print(synthetic(args.pilot_digest)["digest"])
