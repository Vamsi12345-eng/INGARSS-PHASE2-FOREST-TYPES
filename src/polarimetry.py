"""Window averages and polarimetric descriptors."""
import numpy as np
from scipy.ndimage import uniform_filter

EPS = 1e-10


def mean(a, k):
    """Mean over k x k pixels, ignoring missing ones."""
    if np.iscomplexobj(a):
        return mean(a.real, k) + 1j * mean(a.imag, k)
    ok = np.isfinite(a)
    n = uniform_filter(ok.astype("float32"), k, mode="constant")
    s = uniform_filter(np.where(ok, a, 0).astype("float32"), k, mode="constant")
    return np.where(ok & (n >= 0.3), s / n, np.nan).astype("float32")


def db(a):
    return 10 * np.log10(a)


def variation(a, k):
    """Standard deviation of dB over k x k pixels."""
    d = db(a)
    return np.sqrt(np.maximum(mean(d * d, k) - mean(d, k) ** 2, 0))


def full_pol(p, phase, k):
    hh, vv, hv = mean(p["HHHH"], k), mean(p["VVVV"], k), mean((p["HVHV"] + p["VHVH"]) / 2, k)
    c = mean(p["HHVV"], k) * np.exp(1j * phase)
    span = hh + vv + 2 * hv
    f = {"hhvv_db": db(hh / vv), "rvi": 8 * hv / span, "hhvv_coh": np.abs(c) / np.sqrt(hh * vv),
         "hhvv_cos": np.cos(np.angle(c)), "hhvv_sin": np.sin(np.angle(c))}

    # entropy H, anisotropy A, alpha
    t11, t22, t33 = (hh + vv + 2 * c.real) / 2, (hh + vv - 2 * c.real) / 2, 2 * hv
    t12 = ((hh - vv) ** 2 + (2 * c.imag) ** 2) / 4
    root = np.sqrt((t11 - t22) ** 2 / 4 + t12)
    l1, l2 = (t11 + t22) / 2 + root, np.maximum((t11 + t22) / 2 - root, EPS)
    e1 = np.where(t12 > 0, t12 / (t12 + (l1 - t11) ** 2), (t11 >= t22).astype("float32"))
    P = np.stack([l1, l2, t33]) / (l1 + l2 + t33)
    s = np.sort(P, axis=0)
    angle = np.stack([np.arccos(np.sqrt(np.clip(e1, 0, 1))), np.arccos(np.sqrt(np.clip(1 - e1, 0, 1))),
                      np.full(e1.shape, np.pi / 2, "float32")])
    f["H"] = -np.sum(P * np.log(np.maximum(P, EPS)), axis=0) / np.log(3)
    f["A"] = (s[1] - s[0]) / (s[1] + s[0])
    f["alpha"] = np.degrees(np.sum(P * angle, axis=0))

    # Freeman-Durden: volume, surface and double-bounce shares
    volume = np.minimum(8 * hv, span)
    h, v, r = np.maximum(hh - 3 * hv, EPS), np.maximum(vv - 3 * hv, EPS), c - hv
    size = np.minimum(np.abs(r), np.sqrt(h * v) * 0.999)
    r = size * np.exp(1j * np.angle(r))
    surface = r.real >= 0
    weak = (h * v - size ** 2) / np.maximum(h + v + np.where(surface, 2, -2) * r.real, EPS)
    ps, pd = np.where(surface, h + v - 2 * weak, 2 * weak), np.where(surface, 2 * weak, h + v - 2 * weak)
    only_volume = (hh <= 3 * hv) | (vv <= 3 * hv)
    rest, share = np.maximum(span - volume, 0), ps / np.maximum(ps + pd, EPS)
    f["fd_vol"] = np.where(only_volume, 1, volume / span)
    f["fd_surf"] = np.where(only_volume, 0, rest * share / span)
    f["fd_dbl"] = np.where(only_volume, 0, rest * (1 - share) / span)
    return f


def compact_pol(p, sign, k):
    """Stokes parameters and m-chi decomposition."""
    rh, rv, c = mean(p["RHRH"], k), mean(p["RVRV"], k), mean(p["RHRV"], k)
    s0, s1, s2, s3 = rh + rv, rh - rv, 2 * c.real, sign * 2 * c.imag
    m = np.clip(np.sqrt(s1 ** 2 + s2 ** 2 + s3 ** 2) / s0, EPS, 1)
    sin2chi = np.clip(s3 / (m * s0), -1, 1)
    return {"dop": m, "cpr_db": db((s0 - s3) / np.maximum(s0 + s3, EPS)),
            "mchi_odd": m * (1 + sin2chi) / 2, "mchi_even": m * (1 - sin2chi) / 2, "mchi_vol": 1 - m,
            "phase_cos": np.cos(np.angle(c)), "phase_sin": np.sin(np.angle(c))}
