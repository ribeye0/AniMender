"""Monotone visual alignment. Times are in seconds on the concatenated timeline."""
import numpy as np


def normalize(frames):
    pixels = frames.astype(np.float32)
    mean = pixels.mean(axis=1)
    pixels -= mean[:, None]
    contrast = np.linalg.norm(pixels, axis=1)
    # Uniform fields should not become strong anchors after normalization.
    pixels /= np.maximum(contrast, 4 * np.sqrt(frames.shape[1]))[:, None]
    return pixels, mean


def coarse_path(left, right, lt, rt):
    """Weighted longest common subsequence on 2 Hz key images, with free skips."""
    li = np.unique(np.searchsorted(lt, np.arange(0, lt[-1], .5)))
    ri = np.unique(np.searchsorted(rt, np.arange(0, rt[-1], .5)))
    a, am = normalize(left[li])
    b, bm = normalize(right[ri])
    prev = np.zeros(len(ri) + 1, np.float32)
    # Trace only the direction, keeping the long film's memory bounded.
    trace = np.zeros((len(li), len(ri)), np.int8)
    for start in range(0, len(li), 128):
        scores = a[start:start+128] @ b.T
        scores -= np.abs(am[start:start+128, None] - bm) / 128
        for i, score in enumerate(scores, start):
            diagonal = prev[:-1] + (score - .76)
            best = np.maximum.accumulate(np.maximum(diagonal, prev[1:]))
            trace[i] = np.where(best == prev[1:], 0, np.where(best == diagonal, 1, -1))
            prev[1:] = best

    i, j = len(li) - 1, len(ri) - 1
    anchors = []
    while i >= 0 and j >= 0:
        direction = trace[i, j]
        if direction == 1:
            anchors.append((li[i], ri[j]))
        if direction >= 0:
            i -= 1
        if direction != 0:
            j -= 1
    if len(anchors) < 2:
        raise ValueError('Insufficient visual anchors for monotone alignment')
    return np.array(anchors[::-1]).T


def band_scores(left, right, starts, width):
    """Compute only the local comparisons near the coarse path."""
    a, am = normalize(left)
    b, bm = normalize(right)
    scores = np.empty((len(left), width), dtype=np.float32)
    columns = np.arange(width)
    for start in range(0, len(left), 128):
        block = slice(start, start+128)
        indices = starts[block, None] + columns
        corr = np.einsum('ij,ikj->ik', a[block], b[indices])
        scores[block] = corr - np.abs(am[block, None] - bm[indices]) / 128
    return scores


def fine_path(scores, starts):
    """Prefer consecutive frames, allowing repeated frames and forward cuts."""
    n, width = scores.shape
    back = np.empty((n, width), np.int16)
    columns = np.arange(width)
    prev = scores[0].copy()
    # For each candidate j, consider staying, advancing 1 or 2, or a longer skip.
    # At a cut the best prior state must still be at or before j.
    for i in range(1, n):
        j = columns + starts[i] - starts[i-1]
        prefix = np.maximum.accumulate(prev)
        prefix_idx = np.maximum.accumulate(np.where(prev == prefix, columns, 0))
        choice = prefix_idx[np.minimum(j, width-1)]
        best = prev[choice] - .45
        for advance, cost in ((0, .055), (2, .055), (1, 0.)):
            source = j - advance
            valid = (source >= 0) & (source < width)
            candidate = prev[np.clip(source, 0, width-1)] - cost
            improve = valid & (candidate >= best)
            best[improve] = candidate[improve]
            choice[improve] = source[improve]
        back[i] = choice
        # Cap losses on unmatched scenes. A long edit must not pull nearby
        # aligned shots out of position.
        prev = best + np.maximum(scores[i] - .72, 0)
        prev -= prev.max()
    path = np.empty(n, dtype=np.int64)
    path[-1] = prev.argmax()
    for i in range(n-1, 0, -1):
        path[i-1] = back[i, path[i]]
    return path


def motion_prior(left, lt, rt, match, score):
    """Use distinct moving frames to disambiguate holds at different frame rates."""
    change = np.zeros(len(left), dtype=np.float32)
    for start in range(1, len(left), 1024):
        chunk = left[start-1:start+1024].astype(np.float32)
        change[start:start+1024] = np.abs(np.diff(chunk, axis=0)).mean(axis=1)
    anchors = np.flatnonzero((change > 2) & (score > .88))
    if len(anchors) < 3:
        return None
    offset = rt[match[anchors]] - lt[anchors]
    nearest = np.searchsorted(anchors, np.arange(len(left))).clip(1, len(anchors)-1)
    nearest -= (lt-lt[anchors[nearest-1]] < lt[anchors[nearest]]-lt)
    return lt + offset[nearest]


def align(left, right, lt, rt):
    li, ri = coarse_path(left, right, lt, rt)
    # Never spread a long insertion linearly across a matching shot.
    following = np.searchsorted(lt[li], lt).clip(1, len(li)-1)
    before = following - 1
    nearest = np.where(lt-lt[li[before]] <= lt[li[following]]-lt, before, following)
    estimate = rt[ri[nearest]] + lt - lt[li[nearest]]
    width = min(len(rt), 2 * int(np.ceil(1.25 / np.median(np.diff(rt)))) + 1)
    starts = np.searchsorted(rt, estimate) - width//2
    starts = np.maximum.accumulate(starts.clip(0, len(rt)-width))
    scores = band_scores(left, right, starts, width)
    path = fine_path(scores, starts)
    match = starts + path
    score = scores[np.arange(len(lt)), path]
    if abs(np.median(np.diff(lt)) / np.median(np.diff(rt)) - 1) > .01:
        prior = motion_prior(left, lt, rt, match, score)
        if prior is not None:
            distance = np.abs(rt[starts[:, None] + np.arange(width)] - prior[:, None])
            penalty = np.minimum(distance * .25, .06).astype(np.float32)
            path = fine_path(scores - penalty, starts)
            match = starts + path
            score = scores[np.arange(len(lt)), path]
    # Require surrounding evidence. Keep isolated redraws between consistent
    # anchors as inferred matches, without treating a cut as a redraw.
    strong = score >= .86
    support = np.r_[0, np.cumsum(strong)]
    first = np.searchsorted(lt, lt-.5)
    last = np.searchsorted(lt, lt+.5, side='right')
    supported = support[last] - support[first] >= .45 * (last-first)
    reliable = strong & supported
    idx = np.arange(len(lt))
    prev = np.maximum.accumulate(np.where(reliable, idx, 0))
    nxt = np.minimum.accumulate(np.where(reliable, idx, len(lt)-1)[::-1])[::-1]
    drift = (rt[match[nxt]]-rt[match[prev]]) - (lt[nxt]-lt[prev])
    bridge = (reliable[prev] & reliable[nxt] & (lt[nxt]-lt[prev] <= .5)
              & (np.abs(drift) <= .055))
    status = np.where(reliable, 1, np.where(bridge, 2, 0)).astype(np.uint8)
    return match, score, status, len(li)
