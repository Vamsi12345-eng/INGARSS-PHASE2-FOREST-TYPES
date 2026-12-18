"""Radar features for every pixel of the 14 forest types."""
import settings as S  # keep first
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
from polarimetry import compact_pol, db, full_pol, mean, variation

WINDOWS = (3, 7, 15, 41, 101)       # pixels of 24 m
STRIP, EDGE = 600, 64               # rows processed at a time, overlap

with rasterio.open(S.REFERENCE) as r:
    ref = r.read(1)
row, col = np.nonzero(np.isin(ref, S.CODES))
np.savez(os.path.join(S.WORK, "pixels.npz"), row=row.astype("int32"), col=col.astype("int32"), label=ref[row, col])
phase = json.load(open(os.path.join(S.WORK, "phase.json")))


def channels(p, a, b):
    """Power, local variation and ratio of two channels."""
    f = {}
    for t in (a, b):
        f.update({f"{t[:2]}_db{w}": db(mean(p[t], w)) for w in WINDOWS})
        f.update({f"{t[:2]}_sd{w}": variation(p[t], w) for w in (7, 41)})
    f.update({f"{b[:2]}/{a[:2]}_db{w}": f[f"{b[:2]}_db{w}"] - f[f"{a[:2]}_db{w}"] for w in WINDOWS})
    return f


def with_descriptors(p, a, b, describe, phase):
    f = channels(p, a, b)
    for w in (7, 41):
        f.update({f"{n}_w{w}": v for n, v in describe(p, phase, w).items()})
    return f


# feature set: (product, first channel, second channel, polarimetric descriptors)
SETS = {"LDP": ("LDP", "HHHH", "HVHV", None), "SDP": ("SDP", "HHHH", "HVHV", None),
        "LFP_dp": ("LFP", "HHHH", "HVHV", None), "LFP_x": ("LFP", "VVVV", "VHVH", full_pol),
        "SCP": ("SCP", "RHRH", "RVRV", compact_pol)}

for name, (key, a, b, describe) in SETS.items():
    terms = S.PRODUCTS[key][2] if describe else [a, b]
    data = {t: np.load(os.path.join(S.WORK, f"{key}_{t}.npy"), mmap_mode="r") for t in terms}

    def strip(top):
        r0, r1 = max(top - EDGE, 0), top + STRIP + EDGE
        i = slice(*np.searchsorted(row, (top, top + STRIP)))
        p = {t: np.array(v[r0:r1]) for t, v in data.items()}
        with np.errstate(all="ignore"):
            f = with_descriptors(p, a, b, describe, phase[key]) if describe else channels(p, a, b)
        names = sorted(f)
        return names, np.stack([f[n][row[i] - r0, col[i]].astype("float16") for n in names], 1)

    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(strip, range(0, len(ref), STRIP)))
    names = parts[0][0]

    # surroundings: mean power within 4.8 km
    wide = []
    for t in (a, b):
        v = np.array(data[t])
        h, w = v.shape[0] // 8, v.shape[1] // 8
        v = v[:h * 8, :w * 8].reshape(h, 8, w, 8)
        ok = np.isfinite(v)
        total, n = np.where(ok, v, 0).sum((1, 3)).astype("float32"), ok.sum((1, 3)).astype("float32")
        with np.errstate(all="ignore"):
            m = db(uniform_filter(total, 25) / np.maximum(uniform_filter(n, 25), 1e-3) + 1e-6)
        wide.append(m[np.minimum(row // 8, h - 1), np.minimum(col // 8, w - 1)].astype("float16"))

    X = np.hstack([np.concatenate([p[1] for p in parts]), np.stack(wide, 1)])
    np.save(os.path.join(S.WORK, f"X_{name}.npy"), X)
    json.dump(names + ["wide1", "wide2"], open(os.path.join(S.WORK, f"X_{name}.json"), "w"))
    print(name, X.shape, flush=True)
