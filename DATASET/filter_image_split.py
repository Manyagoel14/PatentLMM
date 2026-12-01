import json
from pathlib import Path


# ============================================================
# FILES
# ============================================================

split_file = Path("DATASET/splits/train.txt")
failed_file = Path("DATASET/failed_downloads.txt")
ground_truth_file = Path("DATASET/PatentDesc-355k.json")

output_file = Path(
    "DATASET/splits/train_filtered_without_missing_desc.txt"
)


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

with open(ground_truth_file, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)


# ============================================================
# READ FAILED IMAGE IDs
# ============================================================

failed = set()

with open(failed_file, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()

        if not line:
            continue

        failed.add(line.split()[0])   # first column


# ============================================================
# FILTER SPLIT
# ============================================================

total = 0
removed_failed = 0
removed_missing_desc = 0
removed_not_in_ground_truth = 0
kept = 0


with open(split_file, "r", encoding="utf-8") as fin, \
    open(output_file, "w", encoding="utf-8") as fout:

    for line in fin:

        image = line.strip()

        if not image:
            continue

        total += 1

        # ----------------------------------------------------
        # Remove failed downloads
        # ----------------------------------------------------

        if image in failed:
            removed_failed += 1
            continue

        # ----------------------------------------------------
        # Check if image exists in ground truth
        # ----------------------------------------------------

        if image not in ground_truth:
            removed_not_in_ground_truth += 1
            continue

        # ----------------------------------------------------
        # Check detailed description
        # ----------------------------------------------------

        detailed_desc = (
            ground_truth[image].get("detailed_description") or ""
        )

        if not detailed_desc.strip():
            removed_missing_desc += 1
            continue

        # ----------------------------------------------------
        # Keep image
        # ----------------------------------------------------

        kept += 1
        fout.write(image + "\n")


# ============================================================
# RESULTS
# ============================================================

removed_total = (
    removed_failed
    + removed_missing_desc
    + removed_not_in_ground_truth
)

print("=" * 50)
print("FILTERING RESULTS")
print("=" * 50)

print(f"Total images              : {total}")
print(f"Removed - failed download : {removed_failed}")
print(f"Removed - missing desc    : {removed_missing_desc}")
print(f"Removed - not in GT       : {removed_not_in_ground_truth}")
print(f"Total removed             : {removed_total}")
print(f"Remaining                 : {kept}")

print()
print(f"Saved to                  : {output_file}")

print("=" * 50)