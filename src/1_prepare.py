"""Read the four GCOV files, mask invalid pixels and put every term on the 24 m reference grid."""
import settings as S  # keep first
import csv
import json
import os

import h5py
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform, transform_bounds


def block_mean(a, k):
    h, w = a.shape
    a = a.reshape(h // k, k, w // k, k)
    ok = np.isfinite(a)
    n = ok.sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (np.where(ok, a, 0).sum((1, 3)) / n).astype("float32")
    m[n < k * k / 2] = np.nan
    return m


def read(path, terms, lonlat):
    """Terms averaged to 20 m, with their position and the product details."""
    with h5py.File(path, "r") as f:
        band = "LSAR" if "LSAR" in f["science"] else "SSAR"
        g = f[f"science/{band}/GCOV/grids/frequencyA"]
        info = f[f"science/{band}/identification"]
        x, y = g["xCoordinates"], g["yCoordinates"]
        d = float(x[1] - x[0])
        left, top = float(x[0]) - d / 2, float(y[0]) + d / 2              # coordinates are pixel centres
        epsg = int(g["projection"].attrs["epsg_code"])
        k = round(20 / d)
        s = d * k
        x0, y0, x1, y1 = transform_bounds(4326, epsg, *lonlat)
        H, W = g["mask"].shape
        c0, c1 = max(int((x0 - left) // s), 0) * k, min(int(-((left - x1) // s)) * k, W // k * k)
        r0, r1 = max(int((top - y1) // s), 0) * k, min(int(-((y0 - top) // s)) * k, H // k * k)
        out = {t: [] for t in terms}
        for a in range(r0, r1, 2000):
            rows = slice(a, min(a + 2000, r1))
            m = g["mask"][rows, c0:c1]
            bad = (m == 0) | (m == 255)
            for t in terms:
                v = g[t][rows, c0:c1]
                if np.iscomplexobj(v):
                    v[bad | ~np.isfinite(v)] = np.nan + 1j * np.nan
                    out[t].append(block_mean(v.real, k) + 1j * block_mean(v.imag, k))
                else:
                    v = v.astype("float32")
                    v[bad | ~(v > 0)] = np.nan
                    out[t].append(block_mean(v, k))
        details = [int(info["trackNumber"][()]), int(info["frameNumber"][()]), info["orbitPassDirection"][()].decode(), f"{d:g} m",
                   f"EPSG:{epsg}", " ".join(t for t in g if len(t) == 4 and t.isupper())]
    return {t: np.concatenate(v) for t, v in out.items()}, Affine(s, 0, left + c0 * d, 0, -s, top - r0 * d), epsg, details


def calibrate(p):
    """Phase reference from calm water: HH-VV phase is 0 there, and RH-RV shows odd bounce."""
    p = {t: v[::7, ::7] for t, v in p.items()}
    if "HHVV" in p:
        with np.errstate(invalid="ignore", divide="ignore"):
            water = (10 * np.log10((p["HVHV"] + p["VHVH"]) / 2) < -28) & (p["VVVV"] > p["HHHH"]) & np.isfinite(p["HHVV"])
        return -float(np.angle(p["HHVV"][water].sum()))
    if "RHRV" in p:
        s0 = p["RHRH"] + p["RVRV"]
        water = np.isfinite(p["RHRV"]) & (s0 < np.nanpercentile(s0, 5))
        return 1.0 if p["RHRV"].imag[water].sum() >= 0 else -1.0


def shift(a, b):
    """Offset between two images in pixels, from phase correlation."""
    a, b = (np.nan_to_num(np.log(v) - np.nanmean(np.log(v))) for v in (a, b))
    f = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    c = np.fft.ifft2(f / np.maximum(np.abs(f), 1e-9)).real
    i = np.unravel_index(c.argmax(), c.shape)
    return max(min(q, n - q) for q, n in zip(i, c.shape))


os.makedirs(S.WORK, exist_ok=True)
os.makedirs(S.METRICS, exist_ok=True)
with rasterio.open(S.REFERENCE) as r:
    ref, grid, crs, b = r.read(1), r.transform, r.crs, r.bounds
gx, gy = np.meshgrid(np.linspace(b.left, b.right, 9), np.linspace(b.bottom, b.top, 9))
lon, lat = transform(crs, 4326, gx.ravel(), gy.ravel())
lonlat = min(lon) - 0.02, min(lat) - 0.02, max(lon) + 0.02, max(lat) + 0.02
forest = np.isin(ref, S.CODES)

rows, phase, first = [], {}, None
for key, (_, name, terms) in S.PRODUCTS.items():
    path = S.product_file(key)
    data, place, epsg, details = read(path, terms, lonlat)
    phase[key] = calibrate(data)

    def to_grid(a):
        out = np.full(ref.shape, np.nan, "float32")
        reproject(a, out, src_transform=place, src_crs=epsg, dst_transform=grid, dst_crs=crs,
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
        return out

    for t, v in data.items():
        v = to_grid(v.real.copy()) + 1j * to_grid(v.imag.copy()) if np.iscomplexobj(v) else to_grid(v)
        np.save(os.path.join(S.WORK, f"{key}_{t}.npy"), v)
        if t == terms[0]:
            cover = np.isfinite(v)[forest].mean()
            tile = v[4000:5024, 2600:3624]
            first = tile if first is None else first
            offset = shift(first, tile)
    rows.append([name, os.path.basename(path), *details, " ".join(terms), f"{100 * cover:.1f}%", offset])
    print(rows[-1], flush=True)

json.dump(phase, open(os.path.join(S.WORK, "phase.json"), "w"))
with open(os.path.join(S.METRICS, "product_inventory.csv"), "w", newline="") as f:
    csv.writer(f).writerows([["product", "file", "track", "frame", "orbit", "pixel", "projection", "terms in file", "terms used",
                              "eligible forest with valid data", "shift against L-band DP (24 m pixels)"]] + rows)
