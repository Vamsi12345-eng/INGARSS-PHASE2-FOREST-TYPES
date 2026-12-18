# Problem and Approach

## Problem statement

GeoSense YP Hackathon, InGARSS 2026 (Phase 2 finale, Hyderabad, 4 Dec 2026): "Forest Type Classification Using NISAR L- and S-Band SAR Data: Assessing Multifrequency and Polarimetric Contributions". Problem revealed at 09:00, code and results due at 12:30, talk at 14:00. Same problem and data for all six finalist teams.

Classify 14 forest types of the Western Ghats against a reference forest type map, train on the light squares of a 5 km chessboard and test on the dark squares, lead with macro F1, and answer three questions:

1. **Experiment 1.** L-band DP vs S-band DP vs L+S, 2 Sep 2026.
2. **Experiment 2.** L-band DP (HH, HV taken from the full-pol file) vs L-band full-pol, 18 Sep 2026.
3. **Experiment 3.** S-band DP (2 Sep) vs S-band compact-pol (18 Sep).

## Data

- NISAR L2 GCOV, four files supplied by the organisers:
  - L-DP and S-DP: 10 m, track 113, frame 8, ascending, 2 Sep 2026.
  - L-FP and S-CP: 20 m, track 5, frame 82, descending, 18 Sep 2026.
- Reference: forest type map `Forest_Type_20201.tif` (24 m, EPSG:32644).

## Approach

1. **Preprocessing.** GCOV mask applied (0 invalid, 255 outside), covariance terms block-averaged to 20 m in linear power, then reprojected onto the reference grid. Labels are never resampled. Geolocation checked by phase correlation (0 to 1 pixel shift).
2. **Same pixels for every run.** Only forest pixels covered by all four products are used (82% of the forest; the 18 Sep files have blank strips). 4.9 million test pixels, up to 20,000 training pixels per class.
3. **Features.** Mean dB backscatter in windows from 72 m to 2.4 km, local variation, cross/co ratios, and a 4.8 km mean.
   - Full-pol adds VV, VH, HH-VV coherence and phase, RVI, H/A/alpha and Freeman-Durden. The HH-VV phase offset (+95.5° on this scene) is measured on calm water and removed.
   - Compact-pol adds the Stokes parameters, degree of polarisation, circular polarisation ratio and m-chi (odd, even, volume).
   - L+S puts both feature sets side by side.
4. **Classifier.** Extremely randomised trees (150 trees), every class weighted equally, the same settings for all runs. Class probabilities are smoothed over 600 m within each chessboard colour. The smoothing distance was checked on light squares only (`results/tuning.txt`); it changes macro F1 by about 0.01.
5. **Scoring.** Macro F1, weighted F1 and accuracy on the dark squares, 95% intervals from redrawing whole test squares 500 times.

## Result

| Experiment | Comparison | Gain in macro F1 | 95% interval |
|---|---|---|---|
| 1 | L+S vs L only | **+0.085** | 0.044 to 0.152 |
| 1 | L+S vs S only | **+0.132** | 0.098 to 0.192 |
| 2 | L-band full-pol vs dual-pol | **+0.086** | 0.036 to 0.132 |
| 3 | S-band compact-pol vs dual-pol | **+0.119** | 0.063 to 0.167 |
| check | same L-band channels, 18 Sep vs 2 Sep | +0.018 | -0.025 to 0.049 |

- Two frequencies beat one, full-pol beats dual-pol, and compact-pol beats dual-pol; all intervals exclude zero.
- Experiment 3 compares different dates, orbits and pixel sizes. The check row shows that this alone is worth only +0.018 at L-band, so most of the compact-pol gain is the polarimetry.

## Limits

- **Location matters.** Forest types follow the landscape. Pixel position alone, without radar, scores 0.617, and once position is added the radar modes hardly differ (0.635 to 0.666). With only windows up to 360 m, scores fall to 0.17 to 0.35, but L+S, full-pol and compact-pol still win (`results/extra_checks.csv`). Expect lower scores in a new region.
- **Chessboard colours.** We follow the brief's picture (top-left square light). Swapping the colours gives the same three answers.
- **Rare types.** Lateritic semi-evergreen has 2 training and 3 test squares and is hardly recognised.
- **Reference map.** Its date and accuracy are not given, so scores measure agreement with the map, not with the ground.
- **Not used.** Noise correction (not applied in the products) and the S-band "sample shift" exception flag (22% of S-DP test pixels). On unflagged pixels compact-pol still beats dual-pol by about 0.10.
