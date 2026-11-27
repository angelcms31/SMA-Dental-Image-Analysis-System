"""
compare_yolo_models.py
-----------------------
Compares two trained YOLO weights on the SAME held-out image sets, so the
effect of adding PanoraDent to the training data can be measured fairly.

Evaluation sets (all from yolo_dataset_v3, none used for training by either
model):
  dentex_mendeley_val : DENTEX + Mendeley val images (same seed-42 split the
                        old model's dataset used, so neither model trained on them)
  panoradent_test     : PanoraDent's own test split (images/test_panoradent)

Usage (from backend/):
    python compare_yolo_models.py \
        --old runs_yolo/train_v2_mendeley/weights/best.pt \
        --new runs_yolo/train_v3_panoradent/weights/best.pt \
        --dataset ./yolo_dataset_v3
"""

import argparse
import csv
import os
import tempfile


def write_set(tmp, name, image_paths, names):
    lst = os.path.join(tmp, f"{name}.txt")
    with open(lst, "w") as f:
        f.write("\n".join(image_paths))
    yaml = os.path.join(tmp, f"{name}.yaml")
    with open(yaml, "w") as f:
        f.write(f"train: {lst}\nval: {lst}\nnc: {len(names)}\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    return yaml


def main(old, new, dataset, imgsz, out_csv):
    from ultralytics import YOLO

    names = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
    val_dir = os.path.abspath(os.path.join(dataset, "images", "val"))
    test_dir = os.path.abspath(os.path.join(dataset, "images", "test_panoradent"))
    sets = {
        "dentex_mendeley_val": sorted(os.path.join(val_dir, f) for f in os.listdir(val_dir)
                                      if not f.startswith("panoradent_")),
        "panoradent_test": sorted(os.path.join(test_dir, f) for f in os.listdir(test_dir)),
    }

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for set_name, paths in sets.items():
            yaml = write_set(tmp, set_name, paths, names)
            for model_name, weights in (("old", old), ("new", new)):
                m = YOLO(weights).val(data=yaml, imgsz=imgsz, batch=8, device="cpu",
                                      plots=False, verbose=False,
                                      project=os.path.join(tmp, "val"), name=f"{set_name}_{model_name}")
                row = {"set": set_name, "images": len(paths), "model": model_name,
                       "weights": weights, "mAP50_all": round(float(m.box.map50), 4),
                       "mAP50-95_all": round(float(m.box.map), 4),
                       "precision_all": round(float(m.box.mp), 4),
                       "recall_all": round(float(m.box.mr), 4)}
                per_cls = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
                for i, n in enumerate(names):
                    row[f"mAP50_{n}"] = round(per_cls[i], 4) if i in per_cls else ""
                rows.append(row)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== Old vs new (mAP50) ===")
    for set_name in sets:
        o = next(r for r in rows if r["set"] == set_name and r["model"] == "old")
        n = next(r for r in rows if r["set"] == set_name and r["model"] == "new")
        print(f"\n{set_name} ({o['images']} images)")
        for k in ["mAP50_all", "mAP50-95_all"] + [f"mAP50_{c}" for c in names]:
            print(f"  {k:24s} old {o[k]!s:>7}   new {n[k]!s:>7}")
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--dataset", default="./yolo_dataset_v3")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out_csv", default="yolo_comparison.csv")
    a = p.parse_args()
    main(a.old, a.new, a.dataset, a.imgsz, a.out_csv)
