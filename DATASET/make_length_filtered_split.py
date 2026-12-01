
import json
from pathlib import Path
from transformers import AutoTokenizer
from tqdm import tqdm

# ============================================================
# CONFIGURATION — CHANGE THESE FOR TRAIN / VALIDATION
# ============================================================

SPLIT_FILE = "splits/test_filtered.txt"
OUTPUT_FILE = "splits/test_length_filtered.txt"
JSON_FILE = "PatentDesc-355k.json"

# Use the tokenizer corresponding to your training model.
MODEL_NAME = "liuhaotian/llava-v1.5-7b"

MIN_TOKENS = 250
MAX_TOKENS = 2048

# ============================================================
# LOAD TOKENIZER
# ============================================================

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ============================================================
# LOAD GROUND-TRUTH DESCRIPTIONS
# ============================================================

print(f"Loading ground-truth data from {JSON_FILE}...")

with open(JSON_FILE, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)

print(f"Total entries in JSON: {len(ground_truth):,}")

# ============================================================
# LOAD EXISTING SPLIT
# ============================================================

with open(SPLIT_FILE, "r", encoding="utf-8") as f:
    image_ids = [line.strip() for line in f if line.strip()]

print(f"Images in original split: {len(image_ids):,}")

# ============================================================
# FILTER BY DETAILED DESCRIPTION TOKEN LENGTH
# ============================================================

filtered_ids = []

missing_ids = 0
invalid_descriptions = 0
too_short = 0
too_long = 0
accepted = 0

for image_id in tqdm(image_ids, desc="Filtering images"):
    entry = ground_truth.get(image_id)

    # Skip IDs not present in the ground-truth JSON
    if entry is None:
        missing_ids += 1
        continue

    description = entry.get("detailed_description")

    # Skip missing, empty, or invalid descriptions
    if not isinstance(description, str) or not description.strip():
        invalid_descriptions += 1
        continue

    # Count tokens without adding special tokens
    token_count = len(
        tokenizer.encode(
            description,
            add_special_tokens=False
        )
    )

    if token_count < MIN_TOKENS:
        too_short += 1
        continue

    if token_count > MAX_TOKENS:
        too_long += 1
        continue

    # Keep the original image ID and preserve split order
    filtered_ids.append(image_id)
    accepted += 1

# ============================================================
# SAVE NEW SPLIT
# ============================================================

output_path = Path(OUTPUT_FILE)
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(filtered_ids) + "\n" if filtered_ids else "")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("FILTERING COMPLETE")
print("=" * 55)
print(f"Original split size:       {len(image_ids):,}")
print(f"Accepted (250–2048 tokens): {accepted:,}")
print(f"Too short (<250):          {too_short:,}")
print(f"Too long (>2048):          {too_long:,}")
print(f"Missing JSON entries:      {missing_ids:,}")
print(f"Invalid descriptions:      {invalid_descriptions:,}")
print(f"Output file:               {output_path}")
print("=" * 55)
