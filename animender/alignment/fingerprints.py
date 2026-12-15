"""Decode one luminance thumbnail per displayed frame with its original PTS."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import numpy as np


def cache_key(path, limit, cuda):
    stat = Path(path).stat()
    source = [path, stat.st_size, stat.st_mtime_ns, limit, cuda, 1]
    return hashlib.sha256(json.dumps(source).encode()).hexdigest()[:24]


def ambiguous_pts(pts):
    """Quarantine both sides of small PTS inversions, keeping display order."""
    delta = np.diff(pts)
    # A final B-frame can also precede the penultimate pair in PTS order.
    # Quarantine the entire overlapping interval, including repeated values.
    mask = np.zeros(len(pts), dtype=bool)
    mask[1:] |= pts[1:] <= np.maximum.accumulate(pts[:-1])
    mask[:-1] |= pts[:-1] >= np.minimum.accumulate(pts[:0:-1])[::-1]
    if (len(pts) < 2 or (delta < -2*np.median(delta)).any() or mask.mean() > .01
            or (np.diff(pts[~mask]) <= 0).any()):
        raise ValueError("Severe display timestamp discontinuity")
    return mask


def decode(path, limit, cuda, decoder='cuda'):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-copyts']
    if cuda:
        if decoder == 'cuda':
            cmd += ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
            filters = ''
        elif decoder == 'cpu':
            cmd += ['-threads', '7']
            filters = 'format=nv12,hwupload_cuda,'
        else:
            cmd += ['-hwaccel', 'vaapi', '-hwaccel_device', decoder,
                    '-hwaccel_output_format', 'vaapi']
            filters = 'hwdownload,format=nv12,hwupload_cuda,'
        filters += 'scale_cuda=192:108:format=nv12,hwdownload,format=nv12,extractplanes=y,'
    else:
        cmd += ['-threads', '6']
        filters = 'format=gray,'
    # Omit the sides and the bottom quarter (burned-in subtitle area).
    filters += 'scale=40:24:flags=area,crop=36:16:2:2,settb=AVTB'
    if limit is not None:
        cmd += ['-t', str(limit)]
    with tempfile.NamedTemporaryFile() as timestamps:
        cmd += ['-i', path, '-map', '0:v:0', '-vf', filters,
                '-enc_time_base', 'filter', '-stats_mux_pre', timestamps.name,
                '-stats_mux_pre_fmt', '{pts}', '-fps_mode', 'passthrough',
                '-threads', '1', '-f', 'rawvideo', '-']
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode:
            raise RuntimeError(f'{path}: {result.stderr.decode(errors="replace")[-1500:]}')
        pts = np.loadtxt(timestamps, dtype=np.int64, ndmin=1)
    frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, 576)
    if len(pts) != len(frames):
        raise ValueError(f'Invalid display timestamps: {path}')
    ambiguous_pts(pts)
    return pts, frames


def fingerprints(path, cache, limit=None, cuda=False, decoder='cuda'):
    key = cache_key(path, limit, cuda)
    target = cache / (key + '.npz')
    if target.exists():
        with np.load(target) as data:
            return data['pts'], data['frames']
    pts, frames = decode(path, limit, cuda, decoder)
    if cache_key(path, limit, cuda) != key:
        raise RuntimeError(f'File changed during decode: {path}')
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        np.savez(tmp, pts=pts, frames=frames)
    Path(tmp.name).replace(target)
    return pts, frames


def sources(row):
    yield row['hq_path'], None
    window = row.get('alignment_hint', {}).get('lq_search_window_s')
    for path in row['lq_paths']:
        # Keep original display indices by decoding from the beginning.
        yield path, window[1] if window and len(row['lq_paths']) == 1 else None
