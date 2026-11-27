"""
merge_panoradent_into_dentex_yolo.py
--------------------------------------
Adds PanoraDent (1,295 adult OPGs, CC BY 4.0, YOLO labels, 11 classes) into
an EXISTING DENTEX-based YOLO dataset folder (made by dentex_to_yolo.py,
optionally already merged with Mendeley), so the detector can be retrained
on more data.

PanoraDent -> DENTEX class mapping (by PanoraDent's own class names in its
data.yaml; DENTEX order is 0 Impacted, 1 Caries, 2 Periapical Lesion,
3 Deep Caries):
    2 Dental Caries        -> 1 Caries
    4 Impacted Third Molar -> 0 Impacted
    7 Periapical Lesion    -> 2 Periapical Lesion
All other PanoraDent classes are DROPPED. Note: PanoraDent does not
separate caries from deep caries, so all its caries go to "Caries" (the same
choice made for Mendeley). Images with none of the 3 kept classes are skipped.

Splits follow PanoraDent's own fixed split (splits/split_train_valid_test.csv):
    train -> images/train, valid -> images/val,
    test  -> images/test_panoradent (NOT used in training; kept for a final
             hold-out comparison of the old and new models).
Files are named panoradent_<OPG_NNNN>.png so re-running overwrites instead of
duplicating.

If --sma_algorithm is given, each image is preprocessed exactly like
dentex_to_yolo.py --use_esma / merge_mendeley_into_dentex_yolo.py
(crop_borders=False, so boxes stay aligned). It MUST match how the target
dataset was preprocessed (the deployed model uses enhanced_v2).

Usage:
    python merge_panoradent_into_dentex_yolo.py \
        --panoradent_dir "C:\\Users\\Analyn\\Downloads\\PanoraDent_DiB_v1\\PanoraDent" \
        --target_dataset_dir ./yolo_dataset_v3 \
        --sma_algorithm enhanced_v2

Citation (CC BY 4.0 requires attribution): PanoraDent: an annotated dental
panoramic radiograph dataset with tooth-level findings, Mendeley Data,
doi:10.17632/2w8ppb94s4.1, and the accompanying Data in Brief article.
"""

import argparse
import csv
import os
import shutil
from collections import Counter

import cv2

from sma_preprocess import sma_preprocess

PANORADENT_TO_DENTEX = {
    "2": "1",  # Dental Caries        -> Caries
    "4": "0",  # Impacted Third Molar -> Impacted
    "7": "2",  # Periapical Lesion    -> Periapical Lesion
}
DENTEX_NAMES = {"0": "Impacted", "1": "Caries", "2": "Periapical Lesion", "3": "Deep Caries"}
SPLIT_DIRS = {"train": "train", "valid": "val", "test": "test_panoradent"}


def read_split(panoradent_dir):
    path = os.path.join(panoradent_dir, "splits", "split_train_valid_test.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    id_col = next(c for c in rows[0] if c.lower().startswith("image"))
    split_col = next(c for c in rows[0] if c.lower() == "split")
    return {r[id_col].strip(): r[split_col].strip().lower() for r in rows}


def remap_labels(label_path):
    kept = []
    if not os.path.exists(label_path):
        return kept
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] in PANORADENT_TO_DENTEX:
                kept.append(" ".join([PANORADENT_TO_DENTEX[parts[0]]] + parts[1:]))
    return kept


def main(panoradent_dir, target_dataset_dir, sma_algorithm, seed, esma_d, esma_N, esma_T,
         limit):
    if not os.path.exists(os.path.join(target_dataset_dir, "data.yaml")):
        raise SystemExit(f"{target_dataset_dir} has no data.yaml -- create it with "
                         f"dentex_to_yolo.py first.")
    split_of = read_split(panoradent_dir)
    images_dir = os.path.join(panoradent_dir, "images")
    labels_dir = os.path.join(panoradent_dir, "labels")

    jobs = []
    skipped = 0
    for image_id in sorted(split_of):
        split = SPLIT_DIRS.get(split_of[image_id])
        if split is None:
            raise SystemExit(f"Unknown split '{split_of[image_id]}' for {image_id}")
        stem = os.path.splitext(image_id)[0]
        lines = remap_labels(os.path.join(labels_dir, stem + ".txt"))
        if not lines:
            skipped += 1
            continue
        jobs.append((os.path.join(images_dir, image_id), stem, split, lines))
    print(f"{len(split_of)} PanoraDent images; {len(jobs)} have a Caries/Impacted/"
          f"Periapical box; {skipped} skipped (no kept class).")
    if limit:
        jobs = jobs[:limit]
        print(f"--limit {limit}: only processing the first {len(jobs)}.")

    for split in set(SPLIT_DIRS.values()):
        os.makedirs(os.path.join(target_dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(target_dataset_dir, "labels", split), exist_ok=True)

    per_split, per_class = Counter(), Counter()
    for n, (src, stem, split, lines) in enumerate(jobs, 1):
        out_name = f"panoradent_{stem}.png"
        dst_img = os.path.join(target_dataset_dir, "images", split, out_name)
        dst_lbl = os.path.join(target_dataset_dir, "labels", split, f"panoradent_{stem}.txt")

        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            print(f"  could not read {src}, skipped")
            continue
        if sma_algorithm:
            img = sma_preprocess(img, algorithm=sma_algorithm, d=esma_d, N=esma_N, T=esma_T,
                                 seed=seed, crop_borders=False)
        cv2.imwrite(dst_img, img)
        with open(dst_lbl, "w") as f:
            f.write("\n".join(lines))

        per_split[split] += 1
        for line in lines:
            per_class[(split, line.split()[0])] += 1
        if n % 25 == 0:
            print(f"  ...{n}/{len(jobs)} images written", flush=True)

    print("\nAdded images per split:", dict(per_split))
    print("Added boxes per split and class:")
    for split in SPLIT_DIRS.values():
        counts = {DENTEX_NAMES[c]: per_class[(split, c)] for c in PANORADENT_TO_DENTEX.values()}
        print(f"  {split}: {counts}")
    print(f"\nDone. Train with train_yolo_teeth.py on {target_dataset_dir}/data.yaml "
          f"(same 4 classes). images/test_panoradent is held out: evaluate both the old "
          f"and new best.pt on it afterwards.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panoradent_dir", required=True,
                        help="Folder containing PanoraDent's images/, labels/, splits/")
    parser.add_argument("--target_dataset_dir", required=True,
                        help="Existing DENTEX YOLO dataset folder (has data.yaml)")
    parser.add_argument("--sma_algorithm", choices=["standard", "enhanced", "enhanced_v2", "none"],
                        default="none",
                        help="Must match how the target dataset was preprocessed.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--esma_d", type=int, default=4)
    parser.add_argument("--esma_N", type=int, default=30)
    parser.add_argument("--esma_T", type=int, default=150)
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N qualifying images (for a quick test).")
    args = parser.parse_args()
    algo = None if args.sma_algorithm == "none" else args.sma_algorithm
    main(args.panoradent_dir, args.target_dataset_dir, algo, args.seed,
         args.esma_d, args.esma_N, args.esma_T, args.limit)
