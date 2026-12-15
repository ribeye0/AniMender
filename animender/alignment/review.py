"""Extract a compact side-by-side review from exact PTS in one alignment NPZ."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
import subprocess

import numpy as np


def extract(path, pts):
    # Decode from the preceding keyframe and accept only the recorded PTS.
    cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-copyts', '-threads', '3',
           '-ss', str(max(0, pts/1e6 - .35)), '-t', '3', '-i', path, '-map', '0:v:0',
           '-vf', f"settb=AVTB,select='eq(pts,{pts})',scale=480:-2",
           '-frames:v', '1', '-threads', '1', '-q:v', '3',
           '-f', 'image2pipe', '-vcodec', 'mjpeg', '-']
    image = subprocess.check_output(cmd, timeout=60)
    if not image:
        raise ValueError(f'Frame not found at {pts} us in {path}')
    return base64.b64encode(image).decode()


def render_pair(entry):
    part, lp, lf, lt, hp, hf, ht, score = entry
    left = extract(lp, lt)
    right = extract(hp, ht)
    return f"""<section>
    <h2>LQ {part} · {lt/1e6:.6f} s · #{lf}</h2>
    <h2>HQ · {ht/1e6:.6f} s · #{hf}</h2>
    <img alt="LQ" src="data:image/jpeg;base64,{left}">
    <img alt="HQ" src="data:image/jpeg;base64,{right}">
    <small>比對分數 {score:.4f}</small></section>"""


def main(path, count):
    with np.load(path) as z:
        meta = json.loads(z['metadata'].item())
        valid = np.flatnonzero(z['status'] == 1)
        parts = z['lq_part']
        if count < 2 * len(meta['lq_paths']):
            raise ValueError('Choose at least two samples per part')
        samples = []
        # Include both sides of each file boundary and alternate typical and
        # lower-scoring matches to expose potential errors during review.
        for part, lp in enumerate(meta['lq_paths']):
            candidates = valid[parts[valid] == part]
            if not len(candidates):
                raise ValueError(f'No direct matches for {lp}')
            n = count // len(meta['lq_paths']) + (part < count % len(meta['lq_paths']))
            bins = np.array_split(candidates, min(n, len(candidates)))
            for i, chunk in enumerate(bins):
                if i == 0:
                    index = chunk[0]
                elif i == len(bins)-1:
                    index = chunk[-1]
                elif i % 2:
                    index = chunk[len(chunk)//2]
                else:
                    index = chunk[np.argmin(z['score'][chunk])]
                samples.append((part+1, lp, z['lq_frame'][index], z['lq_pts_us'][index],
                                meta['hq_path'], z['hq_frame'][index],
                                z['hq_pts_us'][index], z['score'][index]))
    title = escape(meta['id'])
    header = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title} · 時序核對</title>
    <style>
    body {{background:#16191c;color:#e0e7eb;max-width:980px;margin:2em auto;padding:0 1rem;
           font:15px system-ui;font-variant-numeric:tabular-nums}}
    h1 {{font-size:1.2rem}} h2 {{font-size:clamp(10px,1.6vw,15px);font-weight:500}}
    section {{display:grid;grid-template-columns:1fr 1fr;gap:0 8px;margin:24px 0}}
    img {{width:100%}} small {{color:#a8b6bd;margin-top:6px}}
    </style><h1>{title} · {len(samples)} 組影格</h1>
    <p>左側為動畫瘋，右側為 VCB。時間與幀號以各自的原始檔案為準，幀號從 0 開始。</p>"""
    with ThreadPoolExecutor(2) as pool:
        content = '\n'.join(pool.map(render_pair, samples))
    target = path.with_suffix('.html')
    target.write_text(header + content + '</html>', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('alignment', type=Path)
    parser.add_argument('--count', type=int, default=50)
    args = parser.parse_args()
    main(args.alignment, args.count)
