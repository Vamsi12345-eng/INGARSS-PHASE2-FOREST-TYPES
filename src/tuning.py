"""Choose the smoothing distance. Uses light squares only: a quarter of each one is held out."""
import settings as S  # keep first
import os

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

z = np.load(os.path.join(S.WORK, "pixels.npz"))
X = [np.load(os.path.join(S.WORK, f"X_{s}.npy"), mmap_mode="r") for s in ("LDP", "SDP", "LFP_dp", "SCP")]
use = np.flatnonzero(np.all([np.isfinite(x[:, 0]) for x in X], axis=0) & ~S.is_test(z["row"], z["col"]))
row, col, y = z["row"][use], z["col"][use], np.searchsorted(S.CODES, z["label"][use])

rng = np.random.default_rng(1)
square, i = np.unique(row // S.SQUARE * 1000 + col // S.SQUARE, return_inverse=True)
held = row % S.SQUARE // 104 * 2 + col % S.SQUARE // 104 == rng.integers(0, 4, len(square))[i]
train = []
for k in range(len(S.CODES)):
    p = np.flatnonzero(~held & (y == k))
    train.append(rng.choice(p, min(S.PER_CLASS, len(p)), replace=False))
train = np.sort(np.concatenate(train))
check = np.flatnonzero(held & (row % 3 == 0) & (col % 3 == 0))
weight = 1 / np.bincount(y[train])[y[train]]
r, c, i = row[check] // 3, col[check] // 3, i[check]

for name, position in (("radar", False), ("radar + position", True)):
    def features(p):
        f = [x[use[p]].astype("float32") for x in X[:2]]
        if position:
            f.append(np.stack([row[p], col[p], row[p] + col[p], row[p] - col[p]], 1))
        return np.nan_to_num(np.hstack(f))

    model = ExtraTreesClassifier(150, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=0)
    P = model.fit(features(train), y[train], sample_weight=weight).predict_proba(features(check))
    for metres in (0, 150, 300, 600, 1200):
        Q = P.copy()
        for q in range(len(square) if metres else 0):          # each square on its own
            m = np.flatnonzero(i == q)
            if len(m):
                a, b = r[m] - r[m].min(), c[m] - c[m].min()
                grid = np.zeros((a.max() + 1, b.max() + 1, P.shape[1]), "float32")
                grid[a, b] = P[m]
                Q[m] = gaussian_filter(grid, (metres / 72, metres / 72, 0))[a, b]
        print(f"{name}, smoothing {metres} m: macro F1 {f1_score(y[check], Q.argmax(1), average='macro'):.3f}, accuracy {(y[check] == Q.argmax(1)).mean():.3f}", flush=True)
