"""Generate resumable frame correspondences from data/manifests/pairs.json."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np

from .fingerprints import ambiguous_pts, cache_key, fingerprints, sources
from .temporal import align


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def timeline(parts):
    """Join in display order while retaining a map to each original file."""
    times = []
    start = 0
    for pts, _ in parts:
        # Only the search clock is interpolated. Keep source PTS in the NPZ.
        bad = ambiguous_pts(pts)
        if bad.any():
            step = np.median(np.diff(pts))
            good = np.flatnonzero(~bad)
            pts = np.interp(np.arange(len(pts)), good, pts[good])
            pts[:good[0]] = pts[good[0]] + np.arange(-good[0], 0)*step
            pts[good[-1]+1:] = pts[good[-1]] + np.arange(1, len(pts)-good[-1])*step
        times.append(start + pts - pts[0])
        start = times[-1][-1] + int(np.median(np.diff(pts)))
    return np.concatenate(times) / 1e6


def alignment_key(row, cuda):
    return hashlib.sha256(json.dumps([
        row, [cache_key(p, limit, cuda) for p, limit in sources(row)],
        ALGORITHM_VERSION
    ], sort_keys=True).encode()).hexdigest()


def process(row, out, cuda):
    uid = row['id']
    target = out / (uid + '.npz')
    key = alignment_key(row, cuda)
    if target.exists():
        with np.load(target) as data:
            info = json.loads(data['metadata'].item())
            if info['key'] == key:
                return info

    started = time.monotonic()
    hq, *parts = [fingerprints(p, out/'cache', limit, cuda)
                  for p, limit in sources(row)]
    hp, right = hq
    left = np.concatenate([frames for _, frames in parts])
    lt = timeline(parts)
    match, score, status, anchors = align(left, right, lt, timeline([hq]))
    part = np.concatenate([np.full(len(p), i, np.int16) for i, (p, _) in enumerate(parts)])
    frame = np.concatenate([np.arange(len(p), dtype=np.int32) for p, _ in parts])
    lp = np.concatenate([p for p, _ in parts])
    unsafe = np.concatenate([ambiguous_pts(p) for p, _ in parts]) | ambiguous_pts(hp)[match]
    status[unsafe] = 0
    usable = status != 0
    if np.any(np.diff(match) < 0) or not usable.any():
        raise ValueError('No reliable monotone path')
    hq_pts = np.where(usable, hp[match], -1)
    hq_frame = np.where(usable, match, -1).astype(np.int32)
    info = {
        'id': uid, 'split': row['split'], 'key': key, 'file': target.name,
        'lq_paths': row['lq_paths'], 'hq_path': row['hq_path'],
        'lq_part_frames': [len(p) for p, _ in parts], 'hq_frames': len(hp),
        'lq_frames_examined': len(lp), 'coarse_anchors': anchors,
        'matched': int((status == 1).sum()), 'inferred': int((status == 2).sum()),
        'ambiguous_pts': int(unsafe.sum()),
        'unresolved': int((~usable).sum()), 'coverage': round(float(usable.mean()), 5),
        'elapsed_s': round(time.monotonic()-started, 2)
    }
    if 'alignment_hint' in row:
        info['alignment_hint'] = row['alignment_hint']
    atomic_write(target, lambda file: np.savez_compressed(
        file, metadata=json.dumps(info, ensure_ascii=False), lq_part=part, lq_frame=frame,
        lq_pts_us=lp, hq_frame=hq_frame, hq_pts_us=hq_pts,
        status=status, score=score.astype(np.float32)))
    return info


def run(args):
    manifest = json.loads(args.manifest.read_text())
    rows = manifest['pairs']
    ids = {r['id'] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError('Empty or duplicate episode IDs')
    if args.id:
        missing = set(args.id) - ids
        if missing:
            raise ValueError(f'Unknown episode IDs: {missing}')
        rows = [r for r in rows if r['id'] in args.id]
    # Restore completed entries first, then process shorter episodes first.
    rows.sort(key=lambda row: (
        not (args.output / (row['id'] + '.npz')).exists(), row['hq_duration_s']
    ))
    name = 'selected.json' if args.id else 'progress.json'
    report = args.output / name
    progress = {'total': len(rows), 'completed': 0, 'failed': {}, 'results': {}}

    def save():
        atomic_write(report, lambda f: f.write(
            (json.dumps(progress, indent=2, ensure_ascii=False)+'\n').encode()))

    for number, row in enumerate(rows, 1):
        uid = row['id']
        progress['current'] = uid
        save()
        print(f"[{number}/{len(rows)}] {uid}", flush=True)
        try:
            info = process(row, args.output, args.cuda)
        except Exception as error:
            progress['failed'][uid] = str(error)
            print(f'{uid}: {error}', file=sys.stderr, flush=True)
        else:
            progress['results'][uid] = info
            progress['completed'] += 1
            print(f"coverage={info['coverage']:.2%} unresolved={info['unresolved']}", flush=True)
        progress['current'] = None
        save()
    return int(bool(progress['failed']))


ALGORITHM_VERSION = 2

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifests/pairs.json'))
    parser.add_argument('--output', type=Path, default=Path('data/alignment'))
    parser.add_argument('--id', action='append', help='Select an episode ID (repeatable)')
    parser.add_argument('--cuda', action='store_true', help='Use NVIDIA decoding and scaling')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Alignment already running in {args.output}')
        sys.exit(run(args))
