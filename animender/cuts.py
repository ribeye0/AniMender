"""Heuristic shot-boundary flags from the same safe area as registration."""

import cv2
import numpy as np


def score(pair):
    a, b = [
        cv2.resize(
            cv2.cvtColor(x[54:810, 40:1880], cv2.COLOR_RGB2GRAY),
            (96, 48),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        / 65535
        for x in pair
    ]
    return float(np.mean(np.abs(a - b)))


def classify(left, right):
    # 0 stable, 1 both likely cut, 2 one-sided change requiring review.
    lo, hi = sorted((left, right))
    if hi < 0.14:
        return 0
    return 1 if lo >= 0.11 and hi - lo < 0.09 else 2
