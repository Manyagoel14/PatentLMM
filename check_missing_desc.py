import json

GROUND_TRUTH_FILE = "DATASET/PatentDesc-355k.json"

SPLIT_FILES = {
    "Train": "./DATASET/splits/train_filtered.txt",
    "Validation": "./DATASET/splits/val_filtered.txt",
    "Test": "./DATASET/splits/test_filtered.txt"
}


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)


# ============================================================
# FUNCTION TO CHECK A SPLIT
# ============================================================

def check_split(split_name, split_file):

    # Load IDs
    with open(split_file, "r", encoding="utf-8") as f:
        split_ids = [line.strip() for line in f if line.strip()]

    # Remove duplicates
    split_ids = set(split_ids)

    missing_brief = 0
    missing_detailed = 0
    missing_both = 0
    not_found = 0

    for image_id in split_ids:

        # Check whether image exists in ground truth
        if image_id not in ground_truth:
            not_found += 1
            continue

        data = ground_truth[image_id]

        detailed_text = data.get("detailed_description") or ""
        brief_text = data.get("brief_description") or ""

        # Missing detailed description
        if not detailed_text.strip():
            missing_detailed += 1

        # Missing brief description
        if not brief_text.strip():
            missing_brief += 1

        # Missing both
        if not brief_text.strip() and not detailed_text.strip():
            missing_both += 1

    valid_entries = len(split_ids) - not_found

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("=" * 60)
    print(f"{split_name.upper()} SPLIT")
    print("=" * 60)

    print(f"Total IDs                    : {len(split_ids)}")
    print(f"Found in ground truth        : {valid_entries}")
    print(f"Not found in ground truth    : {not_found}")

    print()
    print(f"Missing Detailed             : {missing_detailed}")
    print(f"Missing Brief                : {missing_brief}")
    print(f"Missing Both                 : {missing_both}")

    print()
    print(f"Valid Detailed               : {valid_entries - missing_detailed}")
    print(f"Valid Brief                  : {valid_entries - missing_brief}")

    print()


# ============================================================
# CHECK ALL SPLITS
# ============================================================

for split_name, split_file in SPLIT_FILES.items():
    check_split(split_name, split_file)