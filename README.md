# **Team Drishya — 3rd place in the Phase 2 finale of the GeoSense YP Hackathon, InGARSS 2026: forest types from NISAR L- and S-band SAR**

14 forest types in the Western Ghats (coastal Karnataka) from NISAR L- and S-band GCOV, and how much a second frequency and richer polarimetry add.
Problem statement, approach and results: [PROBLEM_AND_APPROACH.md](PROBLEM_AND_APPROACH.md). Slides: [slides/Drishya_Phase2_talk.pptx](slides/Drishya_Phase2_talk.pptx).

Team Drishya: Vamsi and Sushanth Seepana. Phase 1 (surface water, ranked #1): [INGARSS-PROBLEM-AND-SOLUTION](https://github.com/Vamsi12345-eng/INGARSS-PROBLEM-AND-SOLUTION).

![Experiments](results/experiments_1-3.png)

| Run | Macro F1 | Accuracy |
|---|---|---|
| L-DP, 2 Sep | 0.435 | 0.523 |
| S-DP, 2 Sep | 0.389 | 0.506 |
| **L-DP + S-DP, 2 Sep** | **0.521** | 0.616 |
| L-DP (HH, HV from the FP file), 18 Sep | 0.453 | 0.546 |
| **L-FP, 18 Sep** | **0.539** | 0.617 |
| **S-CP, 18 Sep** | **0.508** | 0.586 |

## Code (`src/`)

| File | What it does |
|---|---|
| `settings.py` | paths, products, runs, forest classes, chessboard |
| `1_prepare.py` | masks the four GCOV files, averages to 20 m, puts them on the 24 m reference grid, measures the HH-VV phase offset on calm water |
| `2_features.py` | multi-scale backscatter, texture and ratio features for each product |
| `polarimetry.py` | H/A/alpha, Freeman-Durden, compact-pol Stokes and m-chi |
| `tuning.py` | picks the smoothing distance using light squares only |
| `3_classify.py` | extremely randomised trees: train on light squares, predict all forest pixels |
| `4_report.py` | scores, intervals, confusion matrices, figures and map GeoTIFFs |
| `run_analysis.ps1` | runs everything in order |

## How to run

```
pip install -r requirements.txt
```
Put the four finale `.h5` files in `data/nisar/` and `Forest_Type_20201.tif` in `data/reference/`
(or set `NISAR_DIR`, `REF_DIR`, `WORK_DIR`). Then, from the repo folder:
```
.\src\run_analysis.ps1
```
About 15 minutes on a 48 GB laptop, with 15 GB of temporary files in `data/work/`.

Outputs in `results/`: `results_six_runs.csv`, `results_per_class.csv`, `experiments_1-3.csv` (gains with 95% intervals),
`extra_checks.csv`, `class_counts.csv`, `product_inventory.csv`, confusion matrices, and in `results/maps/` a picture
and a GeoTIFF for each run (band 1: forest type code, band 2: confidence). The GeoTIFFs are not in the repo.
