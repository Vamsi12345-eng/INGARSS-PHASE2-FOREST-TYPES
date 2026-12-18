"""Train on light squares, classify all forest pixels, score on dark squares.

python 3_classify.py             the six runs
python 3_classify.py position    extra check: pixel position added
python 3_classify.py local       extra check: only windows up to 360 m
python 3_classify.py swapped     extra check: chessboard colours swapped
"""
import settings as S  # keep first
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

check = sys.argv[1] if len(sys.argv) > 1 else "main"
SMOOTH = 150 if check == "position" else 600      # metres, see tuning.py
OUT = os.path.join(S.WORK, "results", check)
os.makedirs(OUT, exist_ok=True)

z = np.load(os.path.join(S.WORK, "pixels.npz"))
X, names = {}, {}
for s in ("LDP", "SDP", "LFP_dp", "LFP_x", "SCP"):
    X[s] = np.load(os.path.join(S.WORK, f"X_{s}.npy"), mmap_mode="r")
    names[s] = json.load(open(os.path.join(S.WORK, f"X_{s}.json")))

# the same pixels for every run: those covered by all four products
use = np.flatnonzero(np.all([np.isfinite(x[:, 0]) for x in X.values()], axis=0))
row, col, y = z["row"][use], z["col"][use], np.searchsorted(S.CODES, z["label"][use]).astype("uint8")
test = S.is_test(row, col)
if check == "swapped":
    test = ~test
if check == "main":
    np.savez(os.path.join(S.WORK, "pixels_used.npz"), row=row, col=col, y=y, test=test)

rng = np.random.default_rng(S.SEED)
light = np.flatnonzero(~test)
train = []
for k in range(len(S.CODES)):
    p = light[y[light] == k]
    train.append(rng.choice(p, min(S.PER_CLASS, len(p)), replace=False))
train = np.sort(np.concatenate(train))
weight = 1 / np.bincount(y[train])[y[train]]       # every class counts the same
weight /= weight.mean()


def features(sets, i):
    cols = []
    for s in sets:
        keep = [j for j, n in enumerate(names[s]) if check != "local" or not n.endswith(("41", "101", "wide1", "wide2"))]
        cols.append(X[s][use[i]][:, keep].astype("float32"))
    if check == "position":
        cols.append(np.stack([row[i], col[i], row[i] + col[i], row[i] - col[i]], 1).astype("float32"))
    return np.nan_to_num(np.hstack(cols), posinf=0, neginf=0)


def smooth(P):
    """Average the class probabilities over the neighbourhood, dark and light squares separately."""
    out = np.empty_like(P)
    h, w = row.max() // 4 + 1, col.max() // 4 + 1
    for part in (test, ~test):
        i = np.flatnonzero(part)
        cell, place = (row[i] // 4) * w + col[i] // 4, [(row[i] - 1.5) / 4, (col[i] - 1.5) / 4]

        def average(v):
            a = np.bincount(cell, v, h * w).reshape(h, w).astype("float32")
            return map_coordinates(gaussian_filter(a, SMOOTH / 96), place, order=1, mode="nearest")

        n = np.maximum(average(None), 1e-6)
        for k in range(P.shape[1]):
            out[i, k] = average(P[i, k]) / n
    return out


runs = dict(S.RUNS)
if check == "position":
    runs["position-only"] = ("Position only, no radar", [])
for run, (title, sets) in runs.items():
    model = ExtraTreesClassifier(150, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=S.SEED)
    model.fit(features(sets, train), y[train], sample_weight=weight)
    parts = np.array_split(np.arange(len(use)), 20)
    P = smooth(np.concatenate([model.predict_proba(features(sets, i)).astype("float32") for i in parts]))
    P /= P.sum(1, keepdims=True)
    pred = P.argmax(1).astype("uint8")
    np.savez_compressed(os.path.join(OUT, run + ".npz"), pred=pred, confidence=(P.max(1) * 100).astype("uint8"))
    result = dict(title=title, macro_f1=f1_score(y[test], pred[test], average="macro"), accuracy=accuracy_score(y[test], pred[test]))
    json.dump(result, open(os.path.join(OUT, run + ".json"), "w"))
    print(run, {k: v if k == "title" else round(v, 4) for k, v in result.items()}, flush=True)
