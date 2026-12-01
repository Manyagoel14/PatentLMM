
import json
from rouge_score import rouge_scorer
from tqdm import tqdm

# ----------------------------
# Files
# ----------------------------

PRED_FILE = "results_for_aditi.json"
GT_FILE = "DATASET/aditi/06_qwen_selected_gt.json"

# ----------------------------
# Load
# ----------------------------

with open(PRED_FILE, "r", encoding="utf-8") as f:
    predictions = json.load(f)

with open(GT_FILE, "r", encoding="utf-8") as f:
    gt_data = json.load(f)


# ----------------------------
# Convert GT list into dictionary
# ----------------------------

gt = {}

for item in gt_data:

    image_id = item.get("image_id")
    description = item.get("ground_truth_description", "")

    if image_id:
        gt[image_id] = description


# ----------------------------
# ROUGE scorer
# ----------------------------

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)

scores = {
    "rouge1": {"p": 0, "r": 0, "f": 0},
    "rouge2": {"p": 0, "r": 0, "f": 0},
    "rougeL": {"p": 0, "r": 0, "f": 0},
}

count = 0
missing = 0
skipped = 0


# ----------------------------
# Calculate ROUGE
# ----------------------------

for fig_id, pred in tqdm(predictions.items()):

    # Check if image exists in GT
    if fig_id not in gt:
        missing += 1
        continue

    reference = gt[fig_id]

    # Skip empty or invalid descriptions
    if (
        not isinstance(reference, str)
        or not reference.strip()
        or not isinstance(pred, str)
        or not pred.strip()
    ):
        skipped += 1
        continue

    result = scorer.score(reference, pred)

    for metric in scores:
        scores[metric]["p"] += result[metric].precision
        scores[metric]["r"] += result[metric].recall
        scores[metric]["f"] += result[metric].fmeasure

    count += 1


# ----------------------------
# Results
# ----------------------------

print("\n===========================")
print(f"Total predictions : {len(predictions)}")
print(f"Total ground truth: {len(gt)}")
print(f"Evaluated samples : {count}")
print(f"Missing ids       : {missing}")
print(f"Skipped samples   : {skipped}")
print("===========================\n")

if count == 0:
    raise ValueError("No matching samples found.")

for metric in scores:
    print(metric.upper())
    print(f" Precision : {scores[metric]['p']/count:.4f}")
    print(f" Recall    : {scores[metric]['r']/count:.4f}")
    print(f" F1        : {scores[metric]['f']/count:.4f}")
    print()
