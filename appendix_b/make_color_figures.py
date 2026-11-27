"""
make_color_figures.py
---------------------
Redraws the 15 Appendix B figures as three-panel color figures, using the
thresholds and entropies already saved in output/results.csv. No optimizer is
run and no algorithm code is changed.

  (a) Original OPG (grayscale, after bench_common.prepare_image preprocessing)
  (b) Column A segmentation
  (c) Column B (Full ESMA) segmentation

Segmentations use sma_algorithms.apply_thresholds, then each of its 5 gray
levels is shown with a fixed 5-color viridis map (same colors in both panels).

Usage (from the repo root):
    python appendix_b/make_color_figures.py
Output: appendix_b/output/color/figB_<n>.png (300 dpi)
"""

import ast
import csv
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from bench_common import prepare_image  # noqa: E402
from sma_algorithms import apply_thresholds  # noqa: E402

IMAGES_DIR = os.path.join(ROOT, "Datasets", "images")
CSV_PATH = os.path.join(HERE, "output", "results.csv")
OUT_DIR = os.path.join(HERE, "output", "color")

N_CLASSES = 5
COLORS = plt.cm.viridis(np.linspace(0, 1, N_CLASSES))
CMAP = ListedColormap(COLORS)


def class_map(image, thresholds):
    """Class index 0..4 per pixel, derived from apply_thresholds' gray levels."""
    seg = apply_thresholds(image, thresholds)
    levels = [int(round(255 * i / (N_CLASSES - 1))) for i in range(N_CLASSES)]
    return np.searchsorted(levels, seg)


def class_ranges(thresholds):
    """Inclusive gray-level range of each class, matching apply_thresholds."""
    th = sorted(int(t) for t in thresholds)
    bounds = [0] + th + [256]
    return [(bounds[i], bounds[i + 1] - 1) for i in range(N_CLASSES)]


def fmt_th(th):
    return "[" + ", ".join(str(int(v)) for v in th) + "]"


def wrap(text, width=48):
    return "\n".join(textwrap.wrap(text, width))


def save_figure(path, image, row):
    thA = ast.literal_eval(row["thresholds_A"])
    thB = ast.literal_eval(row["thresholds_B"])
    hA, hB = float(row["entropy_A"]), float(row["entropy_B"])
    hStar = float(row["H_star"])

    h, w = image.shape
    fig_w = 15.0
    fig_h = fig_w / 3 * h / w + 1.3
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[0].set_title(f"(a) Original\n{row['image']}\n"
                      f"Exact optimum: thresholds* = {row['H_star_thresholds']}, "
                      f"H* = {hStar:.4f}", fontsize=8)

    for ax, tag, lab, th, ent in ((axes[1], "(b)", row["column_A"], thA, hA),
                                  (axes[2], "(c)", "Full ESMA", thB, hB)):
        ax.imshow(class_map(image, th), cmap=CMAP, vmin=-0.5, vmax=N_CLASSES - 0.5,
                  interpolation="nearest")
        ax.set_title(f"{tag} {wrap(lab)}\nThresholds = {fmt_th(th)}, "
                     f"Kapur's entropy = {ent:.4f}", fontsize=8)

    for ax in axes:
        ax.set_axis_off()

    rA, rB = class_ranges(thA), class_ranges(thB)
    handles = []
    for i in range(N_CLASSES):
        if rA[i] == rB[i]:
            label = f"Class {i + 1}: {rA[i][0]}–{rA[i][1]}"
        else:
            label = (f"Class {i + 1}: (b) {rA[i][0]}–{rA[i][1]}, "
                     f"(c) {rB[i][0]}–{rB[i][1]}")
        handles.append(Patch(facecolor=COLORS[i], edgecolor="0.4", linewidth=0.5, label=label))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.canvas.draw()  # resolve the aspect-adjusted image positions
    y_img_bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y_img_bottom - 0.01),
               ncol=N_CLASSES, fontsize=7, frameon=False,
               title="Gray-level classes (intensity range)",
               title_fontsize=7, handlelength=1.5, columnspacing=1.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        image, _ = prepare_image(os.path.join(IMAGES_DIR, row["image"]))
        if image is None:
            raise SystemExit(f"Could not read {row['image']}")
        out = os.path.join(OUT_DIR, row["figure"])
        save_figure(out, image, row)
        print(f"{row['table']}: {row['image']} -> {out}")
    print(f"Saved {len(rows)} figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
