"""
compare_seeds.py
------------------
Seed-averaged comparison of the Standard-SMA detector vs the ESMA detector.
One training run per algorithm cannot separate an algorithm effect from training
noise; this scores several runs per algorithm (same recipe, only --seed differs)
and tests the difference of the seed means.

Pre-declared PRIMARY metric: mAP50-95 on test_dentex250 (largest test set).
Everything else is secondary / exploratory -- no multiple-comparison correction.

Test: exact two-sided permutation test on the difference of means over the per-run
values. With k runs per algorithm the smallest possible p is 2 / C(2k, k):
k=3 -> 0.10 (can never reach 0.05), k=4 -> 0.029, k=5 -> 0.008. Use k >= 4.

Usage (run dirs hold weights/best.pt; seed 0 = the original 960px runs):
    python compare_seeds.py \
        --standard runs_yolo/v3_standard_960 runs_yolo/v3seed_standard_960_s1 ... \
        --esma     runs_yolo/v3_enhanced_v2_960 runs_yolo/v3seed_enhanced_v2_960_s1 ... \
        --ds_standard C:/Users/danju/ds_standard --ds_esma C:/Users/danju/ds_enhanced_v2
    python compare_seeds.py --selftest
"""

import argparse
import contextlib
import io
import itertools
import json
import os
import statistics as st

TESTS = ("dentex250", "dentex50", "mendeley")
CLASSES = ("Impacted", "Caries", "Periapical Lesion", "Deep Caries")


def perm_p(a, b):
    """Exact two-sided permutation p-value for |mean(a) - mean(b)|."""
    pooled, k = list(a) + list(b), len(a)
    obs = abs(st.mean(a) - st.mean(b))
    hits = total = 0
    for idx in itertools.combinations(range(len(pooled)), k):
        ga = [pooled[i] for i in idx]
        gb = [pooled[i] for i in range(len(pooled)) if i not in idx]
        hits += abs(st.mean(ga) - st.mean(gb)) >= obs - 1e-12
        total += 1
    return hits / total


def run_metrics(algo, run_dir, ds_dir, cache_dir):
    """{(test, metric): value} for one run; evaluates (and caches JSON) when missing."""
    from evaluate_models import main as evaluate
    out = {}
    for t in TESTS:
        path = os.path.join(cache_dir, f"{algo}_{os.path.basename(run_dir)}_{t}.json")
        if not os.path.exists(path):
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(os.path.join(run_dir, "weights", "best.pt"), os.path.join(ds_dir, f"test_{t}.yaml"),
                         path, None, "cpu")
        r = json.load(open(path))
        out[(t, "mAP50")], out[(t, "mAP50-95")] = r["val"]["mAP50"], r["val"]["mAP50_95"]
        for c, v in r["app_operating_point_conf0_25"].items():
            if v["gt_boxes"]:  # class not evaluable on this set (e.g. Deep Caries on dentex250) -> skipped
                out[(t, f"{c} recall@0.25")], out[(t, f"{c} F1@0.25")] = v["recall"], v["f1"]
    return out


def selftest():
    assert abs(perm_p([1, 2, 3], [10, 11, 12]) - 0.1) < 1e-9      # 2 / C(6,3)
    assert abs(perm_p([1, 2, 3, 4], [10, 11, 12, 13]) - 2 / 70) < 1e-9
    assert perm_p([1, 2, 3], [1, 2, 3]) == 1.0
    print("selftest ok")


def main(a):
    os.makedirs(a.cache_dir, exist_ok=True)
    runs = {"standard": [run_metrics("standard", d, a.ds_standard, a.cache_dir) for d in a.standard],
            "esma": [run_metrics("esma", d, a.ds_esma, a.cache_dir) for d in a.esma]}
    keys = [k for k in runs["standard"][0] if k in runs["esma"][0]]
    k_s, k_e = len(a.standard), len(a.esma)
    print(f"runs per algorithm: standard {k_s}, esma {k_e}")
    if min(k_s, k_e) < 4:
        print("WARNING: fewer than 4 runs per algorithm -> the test cannot reach p < 0.05; read the means/SDs only.")
    rows = []
    print(f"\n{'test':10s} {'metric':26s} {'Standard mean+-sd':>18s} {'ESMA mean+-sd':>16s} {'diff(E-S)':>10s} {'p':>7s}")
    for t, m in sorted(keys, key=lambda k: (TESTS.index(k[0]), k[1])):
        s = [r[(t, m)] for r in runs["standard"]]
        e = [r[(t, m)] for r in runs["esma"]]
        sd = lambda v: st.stdev(v) if len(v) > 1 else float("nan")
        p = perm_p(s, e) if min(len(s), len(e)) > 1 else float("nan")
        star = " *PRIMARY*" if (t, m) == ("dentex250", "mAP50-95") else ""
        print(f"{t:10s} {m:26s} {st.mean(s):8.3f} +-{sd(s):.3f} {st.mean(e):8.3f} +-{sd(e):.3f} {st.mean(e) - st.mean(s):+10.3f} {p:7.3f}{star}")
        rows.append(dict(test=t, metric=m, standard=s, esma=e, p=p))
    json.dump(rows, open(os.path.join(a.cache_dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", nargs="+")
    ap.add_argument("--esma", nargs="+")
    ap.add_argument("--ds_standard")
    ap.add_argument("--ds_esma")
    ap.add_argument("--cache_dir", default="eval/seeds")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
