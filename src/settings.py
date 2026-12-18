import glob
import os

os.environ.setdefault("MKL_THREADING_LAYER", "TBB")   # avoids a numpy crash on Windows

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NISAR_DIR = os.environ.get("NISAR_DIR", os.path.join(ROOT, "data", "nisar"))
REF_DIR = os.environ.get("REF_DIR", os.path.join(ROOT, "data", "reference"))
WORK = os.environ.get("WORK_DIR", os.path.join(ROOT, "data", "work"))
REFERENCE = os.path.join(REF_DIR, "Forest_Type_20201.tif")
METRICS = os.path.join(ROOT, "results")
MAPS = os.path.join(ROOT, "results", "maps")

# product: (file, name, covariance terms used)
PRODUCTS = {
    "LDP": ("NISAR_L2_*_113_A_008_*20260902*.h5", "L-band DP", ["HHHH", "HVHV"]),
    "SDP": ("NISAR_S2_*_113_A_008_*20260902*.h5", "S-band DP", ["HHHH", "HVHV"]),
    "LFP": ("NISAR_L2_*_005_D_082_*20260918*.h5", "L-band FP", ["HHHH", "HVHV", "VHVH", "VVVV", "HHVV"]),
    "SCP": ("NISAR_S2_*_005_D_082_*20260918*.h5", "S-band CP", ["RHRH", "RVRV", "RHRV"]),
}

# run: (title, feature sets). LFP_dp is HH + HV from the FP product, LFP_x is everything FP adds.
RUNS = {
    "E1_L-DP_20260902": ("L-DP, 2 Sep", ["LDP"]),
    "E1-E3_S-DP_20260902": ("S-DP, 2 Sep", ["SDP"]),
    "E1_L-DP+S-DP_20260902": ("L-DP + S-DP, 2 Sep", ["LDP", "SDP"]),
    "E2_L-DP-from-FP_20260918": ("L-DP (from FP), 18 Sep", ["LFP_dp"]),
    "E2_L-FP_20260918": ("L-FP, 18 Sep", ["LFP_dp", "LFP_x"]),
    "E3_S-CP_20260918": ("S-CP, 18 Sep", ["SCP"]),
}

# code: (forest type, short name, map colour)
CLASSES = {
    5: ("West Coast tropical evergreen", "Evergreen", "#00441b"),
    14: ("West Coast semi-evergreen", "Semi-evergreen", "#238b45"),
    16: ("Secondary evergreen Dipterocarp", "Sec. Dipterocarp", "#74c476"),
    29: ("Lateritic semi-evergreen", "Lateritic semi-ev.", "#00e5c8"),
    33: ("Very moist teak", "Very moist teak", "#08519c"),
    34: ("Moist teak", "Moist teak", "#4292c6"),
    36: ("Southern moist mixed deciduous", "Moist deciduous", "#fdae61"),
    37: ("Secondary moist mixed deciduous", "Sec. moist decid.", "#fee08b"),
    83: ("Dry teak", "Dry teak", "#9ecae1"),
    85: ("Southern dry mixed deciduous", "Dry deciduous", "#d7301f"),
    90: ("Dry deciduous scrub", "Dry scrub", "#7f0000"),
    93: ("Dry grassland", "Dry grassland", "#d9d9a0"),
    126: ("Nilgiri subtropical hill", "Subtropical hill", "#6a51a3"),
    127: ("Sub-tropical hill savannah", "Hill savannah", "#df65b0"),
}
CODES = np.array(sorted(CLASSES))
SHORT = [CLASSES[c][1] for c in CODES]
SQUARE = 208        # 5 km in reference pixels
PER_CLASS = 20000   # training pixels per class
SEED = 42


def is_test(row, col):
    """True in dark squares. The top-left square is light."""
    return (row // SQUARE + col // SQUARE) % 2 == 1


def product_file(key):
    return glob.glob(os.path.join(NISAR_DIR, PRODUCTS[key][0]))[0]
