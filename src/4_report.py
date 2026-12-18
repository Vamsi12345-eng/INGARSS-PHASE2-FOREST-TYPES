"""Scores on the dark squares, comparison of the runs, and maps."""
import settings as S  # keep first
import json
import os

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

K = len(S.CODES)
RUNS = list(S.RUNS)
TITLE = {r: S.RUNS[r][0] for r in RUNS}
os.makedirs(S.MAPS, exist_ok=True)
with rasterio.open(S.REFERENCE) as r:
    ref, profile = r.read(1), r.profile
z = np.load(os.path.join(S.WORK, "pixels_used.npz"))
row, col, y, test = z["row"], z["col"], z["y"], z["test"]


def save(table, name):
    table.to_csv(os.path.join(S.METRICS, name), index=False, encoding="utf-8-sig", float_format="%.3f")


def f1(c):
    """F1 of each class from a confusion matrix (reference in rows)."""
    n = c.sum(-1)
    return np.where(n > 0, 2 * np.diagonal(c, axis1=-2, axis2=-1) / np.maximum(n + c.sum(-2), 1), np.nan)


# training and test pixels
r, c = np.nonzero(np.isin(ref, S.CODES))
code, dark = ref[r, c], S.is_test(r, c)
count = lambda a: np.array([(a == k).sum() for k in S.CODES])
light_used = np.bincount(y[~test], minlength=K)
save(pd.DataFrame({"code": S.CODES, "forest type": [S.CLASSES[k][0] for k in S.CODES], "light squares": count(code[~dark]),
                   "dark squares": count(code[dark]), "training pixels used": np.minimum(light_used, S.PER_CLASS),
                   "test pixels used": np.bincount(y[test], minlength=K)}), "class_counts.csv")

# scores of each run; intervals come from redrawing whole test squares 500 times
squares, sq = np.unique((row[test] // S.SQUARE) * 1000 + col[test] // S.SQUARE, return_inverse=True)
pick = np.random.default_rng(S.SEED).integers(0, len(squares), (500, len(squares)))
pred, matrix, spread, summary, classes = {}, {}, {}, [], []
for run in RUNS:
    with np.load(os.path.join(S.WORK, "results", "main", run + ".npz")) as q:
        pred[run] = q["pred"], q["confidence"]
    p = pred[run][0][test]
    per_square = np.bincount(sq * K * K + y[test].astype(int) * K + p, minlength=len(squares) * K * K).reshape(-1, K, K)
    m = matrix[run] = per_square.sum(0)
    spread[run] = np.array([np.nanmean(f1(per_square[i].sum(0))) for i in pick])
    n, hit = m.sum(1), np.diag(m)
    recall, precision, score = hit / n, hit / np.maximum(m.sum(0), 1), f1(m)
    agree, chance = hit.sum() / n.sum(), (n * m.sum(0)).sum() / n.sum() ** 2
    summary.append([run, TITLE[run], score.mean(), (score * n).sum() / n.sum(), agree, recall.mean(), (agree - chance) / (1 - chance), n.sum()])
    classes += [[run, S.CODES[k], S.CLASSES[S.CODES[k]][0], n[k], recall[k], precision[k], score[k]] for k in range(K)]
    pd.DataFrame(m, S.SHORT, S.SHORT).to_csv(os.path.join(S.METRICS, f"{run}_confusion_matrix.csv"), encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    share = 100 * m / n[:, None]
    ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
    for i, j in zip(*np.nonzero(share >= 0.5)):
        ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if share[i, j] > 55 else "black")
    ax.set_xticks(range(K), S.SHORT, rotation=45, ha="right")
    ax.set_yticks(range(K), [f"{a}  ({b:,})" for a, b in zip(S.SHORT, n)])
    ax.set(xlabel="Mapped as", ylabel="Reference (test pixels)", title=f"{TITLE[run]}: % of each forest type. Macro F1 {score.mean():.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(S.METRICS, f"{run}_confusion_matrix.png"), dpi=130)
    plt.close(fig)

summary = pd.DataFrame(summary, columns=["run", "data", "macro F1", "weighted F1", "overall accuracy", "balanced accuracy", "kappa", "test pixels"])
classes = pd.DataFrame(classes, columns=["run", "code", "forest type", "test pixels", "producer's accuracy", "user's accuracy", "F1"])
save(summary, "results_six_runs.csv")
save(classes, "results_per_class.csv")

# experiments 1 to 3
L, SB, LS, LF, FP, CP = RUNS
score = dict(zip(RUNS, summary["macro F1"]))
pairs = [("1", "L+S vs L only", LS, L), ("1", "L+S vs S only", LS, SB), ("2", "L-band: FP vs DP", FP, LF), ("3", "S-band: CP vs DP", CP, SB),
         ("check", "Same L-band channels, 18 Sep vs 2 Sep", LF, L)]
save(pd.DataFrame([[e, name, score[a] - score[b], *np.percentile(spread[a] - spread[b], [2.5, 97.5])] for e, name, a, b in pairs],
                  columns=["experiment", "comparison", "gain in macro F1", "95% from", "95% to"]), "experiments_1-3.csv")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, gridspec_kw=dict(width_ratios=[3, 2, 2]))
for ax, name, group in zip(axes, ("Experiment 1: L + S", "Experiment 2: L-band FP vs DP", "Experiment 3: S-band CP vs DP"), ([L, SB, LS], [LF, FP], [SB, CP])):
    v = [score[q] for q in group]
    ends = np.array([np.percentile(spread[q], [2.5, 97.5]) for q in group])
    ax.bar(range(len(v)), v, 0.6, color=["#4472C4"] * (len(v) - 1) + ["#ED7D31"])
    ax.errorbar(range(len(v)), v, yerr=[v - ends[:, 0], ends[:, 1] - v], fmt="none", ecolor="black", capsize=4, lw=1)
    for i, q in enumerate(v):
        ax.text(i, ends[i, 1] + 0.01, f"{q:.3f}", ha="center", fontweight="bold")
    ax.set_xticks(range(len(v)), [TITLE[q].replace(", ", "\n").replace(" (from FP)", "\nfrom FP") for q in group])
    ax.set_title(name, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set(ylabel="Macro F1 on test squares", ylim=(0, 0.65))
fig.tight_layout()
fig.savefig(os.path.join(S.METRICS, "experiments_1-3.png"), dpi=150)

fig, ax = plt.subplots(figsize=(11, 5))
order = np.argsort(-matrix[L].sum(1))
F = np.array([f1(matrix[q]) for q in RUNS])[:, order]
ax.imshow(F, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
for i, j in np.ndindex(F.shape):
    ax.text(j, i, f"{F[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if F[i, j] > 0.7 else "black")
ax.set_xticks(range(K), [S.SHORT[k] for k in order], rotation=40, ha="right")
ax.set_yticks(range(len(RUNS)), TITLE.values())
ax.set_title("F1 of each forest type (most common on the left)")
fig.tight_layout()
fig.savefig(os.path.join(S.METRICS, "results_per_class.png"), dpi=150)

# extra checks, if they were run
extra = {}
for check, name in (("main", "main result"), ("swapped", "chessboard colours swapped"), ("local", "windows up to 360 m only"), ("position", "pixel position added")):
    folder = os.path.join(S.WORK, "results", check)
    if os.path.isdir(folder):
        done = [json.load(open(os.path.join(folder, f))) for f in os.listdir(folder) if f.endswith(".json")]
        extra[name] = {d["title"]: d["macro_f1"] for d in done}
table = pd.DataFrame(extra).reindex([*TITLE.values(), "Position only, no radar"]).dropna(how="all")
save(table.rename_axis("macro F1").reset_index(), "extra_checks.csv")

# maps
colours = ListedColormap(["#ffffff", "#e4e4e4", "#b8b8b8"] + [S.CLASSES[k][2] for k in S.CODES])
legend = [Patch(color=S.CLASSES[k][2], label=f"{k}  {S.CLASSES[k][0]}") for k in S.CODES] + \
         [Patch(color="#b8b8b8", label="Forest without data on 18 Sep"), Patch(color="#e4e4e4", label="Not a target class")]
t = profile["transform"]
extent = [t.c / 1e3, (t.c + t.a * ref.shape[1]) / 1e3, (t.f + t.e * ref.shape[0]) / 1e3, t.f / 1e3]


def draw(ax, k, title):
    a = np.select([np.isin(ref, (201, 202, 203)), np.isin(ref, S.CODES)], [1, 2], 0).astype("uint8")
    a[row, col] = k + 3
    ax.imshow(a[::4, ::4], cmap=colours, vmin=-0.5, vmax=K + 2.5, interpolation="nearest", extent=extent)
    ax.set_title(title, fontsize=11)


def one_map(k, title, name, note=""):
    fig, ax = plt.subplots(figsize=(11.5, 9))
    draw(ax, k, title)
    ax.set(xlabel="Easting (km, EPSG:32644)" + note, ylabel="Northing (km)")
    ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(S.MAPS, name), dpi=150)
    plt.close(fig)


one_map(y, "Reference forest types", "reference.png")
fig, axes = plt.subplots(2, 4, figsize=(17, 12))
for ax in axes.flat:
    ax.axis("off")
draw(axes.flat[0], y, "Reference\n")
profile.update(driver="GTiff", dtype="uint8", count=2, nodata=255, compress="deflate")
for ax, run in zip(axes.flat[1:], RUNS):
    k, confidence = pred[run]
    draw(ax, k, f"{TITLE[run]}\nmacro F1 {score[run]:.3f}")
    one_map(k, f"{TITLE[run]}. Macro F1 on test squares: {score[run]:.3f}", run + ".png", "\nLight squares were used for training and look better than the real accuracy")
    bands = np.full((2, *ref.shape), 255, "uint8")
    bands[0, row, col], bands[1, row, col] = S.CODES[k], confidence
    with rasterio.open(os.path.join(S.MAPS, run + ".tif"), "w", **profile) as w:
        w.write(bands)
        w.descriptions = "forest type code", "confidence (%)"
axes.flat[7].legend(handles=legend, loc="center", frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(S.MAPS, "all_six_runs.png"), dpi=130)

fig, ax = plt.subplots(figsize=(7.5, 9))
a = np.isin(ref, S.CODES) * (1 + S.is_test(*np.ogrid[:ref.shape[0], :ref.shape[1]]))
ax.imshow(a[::4, ::4], cmap=ListedColormap(["white", "#a6cee3", "#1f3b5c"]), interpolation="nearest", extent=extent)
ax.legend(handles=[Patch(color="#a6cee3", label="Light: training"), Patch(color="#1f3b5c", label="Dark: test")], loc="lower left")
ax.set(title="5 km chessboard over the forest", xlabel="Easting (km, EPSG:32644)")
fig.tight_layout()
fig.savefig(os.path.join(S.MAPS, "chessboard.png"), dpi=130)
print(summary.round(3).to_string())
