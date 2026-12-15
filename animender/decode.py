"""Bounded exact-PTS decoding for paired, potentially overlapping samples."""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .color import probe, rgb_filter


def decode(path, times):
    """Decode one seek window. Preserve request order, including duplicate PTS."""
    wanted = np.asarray(times, dtype=np.int64)
    unique = np.unique(wanted)
    if not 1 <= len(unique) <= 32:
        raise ValueError("Expected 1 to 32 distinct frames per window")
    condition = "+".join(f"eq(pts,{t})" for t in unique)
    stream = probe(path)
    vf = f"settb=AVTB,select='{condition}'," + rgb_filter(stream)
    start = max(0.0, unique[0] / 1e6 - 0.5)
    length = unique[-1] / 1e6 - start + 1.0
    with tempfile.NamedTemporaryFile() as pts, tempfile.TemporaryFile() as pixels:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-copyts",
            "-threads",
            "3",
            "-filter_threads",
            "2",
            "-ss",
            str(start),
            "-t",
            str(length),
            "-i",
            path,
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-enc_time_base",
            "filter",
            "-stats_enc_pre",
            pts.name,
            "-stats_enc_pre_fmt",
            "{pts}",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(unique)),
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
        subprocess.run(cmd, stdout=pixels, check=True, timeout=90 + length)
        actual = np.asarray(pts.read().split(), dtype=np.int64)
        shape = (len(unique), stream["height"], stream["width"], 3)
        if not np.array_equal(actual, unique) or pixels.tell() != np.prod(shape) * 2:
            raise ValueError(f"Expected PTS {unique} but decoded {actual} in {path}")
        # The mapped file stays alive only while frames from this window are used.
        data = np.memmap(pixels, dtype="<u2", mode="r", shape=shape)
    return [data[i] for i in np.searchsorted(unique, wanted)]


def windows(z, selected, batch_size, gap_us=4_000_000):
    group = []
    for i in selected:
        if group:
            j = group[-1]
            if (
                len(group) >= batch_size
                or z["lq_part"][i] != z["lq_part"][j]
                or any(
                    z[k][i] - z[k][j + 1] > gap_us for k in ("lq_pts_us", "hq_pts_us")
                )
            ):
                yield group
                group = []
        group.append(i)
    if group:
        yield group


def paired(row, z, selected, batch_size):
    if not 1 <= batch_size <= 16:
        raise ValueError("batch_size must be in [1, 16]")
    with ThreadPoolExecutor(2) as pool:
        for group in windows(z, selected, batch_size):
            positions = np.array(group)[:, None] + [0, 1]
            lq_path = row["lq_paths"][z["lq_part"][group[0]]]
            left = pool.submit(decode, lq_path, z["lq_pts_us"][positions].ravel())
            right = pool.submit(
                decode, row["hq_path"], z["hq_pts_us"][positions].ravel()
            )
            for k, i in enumerate(group):
                yield (
                    i,
                    left.result()[2 * k : 2 * k + 2],
                    right.result()[2 * k : 2 * k + 2],
                )
            del left, right
