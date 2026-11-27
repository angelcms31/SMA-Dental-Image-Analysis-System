"""
run_appendix_b.py
------------------
Appendix B simulations: one-at-a-time component removal from ESMA.

For each of the 3 objectives, 5 simulations (15 total), each on a different
OPG image. Column B = full ESMA (enhanced_sma defaults). Column A = ESMA with
ONLY that objective's component reverted, via existing enhanced_sma keyword
overrides (no algorithm code is modified here):

  Objective 1, A: k=1
  Objective 2, A: init="uniform", canonical=False, accept_equal=False
  Objective 3, A: adapt="cr_pd", delta=0, gamma=0  (a fixed at a0 = 1.0)

Settings: d=4, N=30, T=100, lb=0, ub=255, seed = 1000 + simulation number
(same seed for A and B). H* = exact optimum from kapur_optimal_thresholds (DP).
Images: first 15 of the hold-out split of Datasets/images
(bench_common.select_subset(..., "holdout", seed=42)), preprocessed with
bench_common.prepare_image (grayscale + black/white border autocrop).

Usage (from the repo root):
    python appendix_b/run_appendix_b.py
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench_common import list_images, prepare_image, select_subset  # noqa: E402
from sma_algorithms import apply_thresholds, enhanced_sma, kapur_optimal_thresholds  # noqa: E402

IMAGES_DIR = os.path.join(ROOT, "Datasets", "images")
OUT_DIR = os.path.join(HERE, "output")
SOURCE = "Mendeley Dental OPG X-ray dataset"
D, N, T = 4, 30, 100
LB, UB = 0, 255
SPLIT_SEED = 42
OPT_TOL = 1e-6

LABEL_B = "Full ESMA"
OBJECTIVES = [
    (1, "Multi-Leader Guidance",
     "Single leader, k = 1 (ESMA without Objective 1)",
     {"k": 1}),
    (2, "Quasi-Uniform Initialization and Ordered Search",
     "Random initialization, unordered, strict acceptance (ESMA without Objective 2)",
     {"init": "uniform", "canonical": False, "accept_equal": False}),
    (3, "Success-Rate Adaptive Control",
     "Fixed bound, a = 1.0 (ESMA without Objective 3)",
     {"adapt": "cr_pd", "delta": 0.0, "gamma": 0.0}),
]
SIMS_PER_OBJ = 5


def last_improved_iter(convergence):
    """Iteration index (0 = initial population) at which the best value last increased."""
    c = np.asarray(convergence)
    inc = np.nonzero(np.diff(c) > 0)[0]
    return int(inc[-1] + 1) if inc.size else 0


def run(prob, seed, overrides):
    r = enhanced_sma(prob, d=D, N=N, T=T, lb=LB, ub=UB, seed=seed, **overrides)
    return {
        "thresholds": r["thresholds"],
        "entropy": float(r["fitness"]),
        "iterations_used": int(r["iterations_used"]),
        "last_improved": last_improved_iter(r["convergence"]),
    }


def fmt_th(th):
    return "[" + ", ".join(str(int(v)) for v in th) + "]"


def save_figure(path, image, resA, resB, labelA, title):
    segA = apply_thresholds(image, resA["thresholds"])
    segB = apply_thresholds(image, resB["thresholds"])
    h, w = image.shape
    fig_w = 12.0
    fig_h = fig_w / 2 * h / w + 1.6
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    for ax, seg, tag, lab, res in ((axes[0], segA, "(a)", labelA, resA),
                                   (axes[1], segB, "(b)", LABEL_B, resB)):
        ax.imshow(seg, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"{tag} {lab}\nThresholds = {fmt_th(res['thresholds'])}, "
                     f"Kapur's entropy = {res['entropy']:.4f}", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = select_subset(list_images(IMAGES_DIR), "holdout", seed=SPLIT_SEED)
    n_total = len(OBJECTIVES) * SIMS_PER_OBJ
    if len(paths) < n_total:
        raise SystemExit(f"Need {n_total} images, found {len(paths)}")
    paths = paths[:n_total]
    assert len(set(os.path.basename(p) for p in paths)) == n_total

    print(f"Source: {SOURCE} ({IMAGES_DIR})")
    print(f"Settings: d={D}, N={N}, T={T}, bounds=[{LB}, {UB}]")
    print("Images (hold-out split, seed 42), in simulation order:")
    for i, p in enumerate(paths, 1):
        print(f"  B.{i}: {os.path.basename(p)}")
    print()

    rows, md = [], ["# Appendix B Simulation Results", ""]
    summary = {}
    sim = 0
    for obj, obj_name, labelA, overrides in OBJECTIVES:
        summary[obj] = {"A": [], "B": []}
        for s in range(1, SIMS_PER_OBJ + 1):
            sim += 1
            path = paths[sim - 1]
            fname = os.path.basename(path)
            seed = 1000 + sim
            image, prob = prepare_image(path)
            if image is None:
                raise SystemExit(f"Could not read {path}")
            h_star, th_star = kapur_optimal_thresholds(prob, D)
            resA = run(prob, seed, overrides)
            resB = run(prob, seed, {})
            for res in (resA, resB):
                res["gap"] = h_star - res["entropy"]
                res["reached"] = "Yes" if res["gap"] <= OPT_TOL else "No"
            summary[obj]["A"].append(resA)
            summary[obj]["B"].append(resB)

            print(f"Table B.{sim}  Objective {obj}, Simulation {s}: {fname}  seed={seed}")
            print(f"  H* = {h_star!r}  thresholds* = {th_star}")
            for tag, res in (("A", resA), ("B", resB)):
                print(f"  {tag}: th={res['thresholds']} H={res['entropy']!r} gap={res['gap']!r} "
                      f"iters={res['iterations_used']} last_impr={res['last_improved']} reached={res['reached']}")

            rows.append({
                "table": f"B.{sim}", "objective": obj, "objective_name": obj_name, "simulation": s,
                "image": fname, "source_dataset": SOURCE,
                "d": D, "N": N, "T": T, "seed": seed,
                "column_A": labelA, "column_B": LABEL_B,
                "A_overrides": repr(overrides), "B_overrides": "{} (enhanced_sma defaults)",
                "thresholds_A": fmt_th(resA["thresholds"]), "thresholds_B": fmt_th(resB["thresholds"]),
                "entropy_A": repr(resA["entropy"]), "entropy_B": repr(resB["entropy"]),
                "H_star": repr(h_star), "H_star_thresholds": fmt_th(th_star),
                "gap_A": repr(resA["gap"]), "gap_B": repr(resB["gap"]),
                "iterations_used_A": resA["iterations_used"], "iterations_used_B": resB["iterations_used"],
                "last_improved_iter_A": resA["last_improved"], "last_improved_iter_B": resB["last_improved"],
                "reached_optimum_A": resA["reached"], "reached_optimum_B": resB["reached"],
                "figure": f"figB_{sim}.png",
            })

            md += [f"### Table B.{sim} Objective {obj}, Simulation {s}: {fname}", "",
                   f"| Measure | {labelA} | {LABEL_B} |", "|---|---|---|",
                   f"| Input image | {fname} | {fname} |",
                   f"| Source dataset | {SOURCE} | {SOURCE} |",
                   f"| Settings (d, N, T, seed) | d = {D}, N = {N}, T = {T}, seed = {seed} | "
                   f"d = {D}, N = {N}, T = {T}, seed = {seed} |",
                   f"| Thresholds returned | {fmt_th(resA['thresholds'])} | {fmt_th(resB['thresholds'])} |",
                   f"| Kapur's entropy | {resA['entropy']:.4f} | {resB['entropy']:.4f} |",
                   f"| Exact optimum H* | {h_star:.4f} | {h_star:.4f} |",
                   f"| Gap to H* | {resA['gap']:.6f} | {resB['gap']:.6f} |",
                   f"| Iterations used | {resA['iterations_used']} | {resB['iterations_used']} |",
                   f"| Reached the exact optimum? | {resA['reached']} | {resB['reached']} |",
                   "", f"Figure: figB_{sim}.png", ""]

            save_figure(os.path.join(OUT_DIR, f"figB_{sim}.png"), image, resA, resB, labelA,
                        f"Figure B.{sim}  Objective {obj}, Simulation {s}: {fname} "
                        f"(d = {D}, N = {N}, T = {T}, seed = {seed}; H* = {h_star:.4f})")
            print()

    with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    md += ["## Summary per objective", "",
           "| Objective | Column | Reached H* (of 5) | Mean gap | Mean iterations used |",
           "|---|---|---|---|---|"]
    print("SUMMARY")
    for obj, obj_name, labelA, _ in OBJECTIVES:
        print(f"Objective {obj} ({obj_name})")
        for col, lab in (("A", labelA), ("B", LABEL_B)):
            rs = summary[obj][col]
            n_hit = sum(r["reached"] == "Yes" for r in rs)
            mg = float(np.mean([r["gap"] for r in rs]))
            mi = float(np.mean([r["iterations_used"] for r in rs]))
            print(f"  {col} {lab}: reached H* {n_hit}/5 | mean gap {mg!r} | mean iterations {mi}")
            md.append(f"| {obj} | {lab} | {n_hit}/5 | {mg:.6f} | {mi:.1f} |")
    md.append("")
    with open(os.path.join(OUT_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nSaved results.csv, results.md and figB_1..{n_total}.png to {OUT_DIR}")


if __name__ == "__main__":
    main()
