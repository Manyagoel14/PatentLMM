import json
from rouge_score import rouge_scorer
from tqdm import tqdm

# ----------------------------
# Files
# ----------------------------
PRED_FILE = "results_for_1000_try3_3.json"
GT_FILE = "DATASET/PatentDesc-355k.json"

# compare against
DESC_TYPE = "detailed_description"
# DESC_TYPE = "brief_description"

# ----------------------------
# Load
# ----------------------------
with open(PRED_FILE, "r") as f:
    predictions = json.load(f)

with open(GT_FILE, "r") as f:
    gt = json.load(f)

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

for fig_id, pred in tqdm(predictions.items()):

    if fig_id not in gt:
        missing += 1
        continue

    reference = gt[fig_id][DESC_TYPE]

    result = scorer.score(reference, pred)

    for metric in scores:
        scores[metric]["p"] += result[metric].precision
        scores[metric]["r"] += result[metric].recall
        scores[metric]["f"] += result[metric].fmeasure

    count += 1

print("\n===========================")
print(f"Evaluated samples : {count}")
print(f"Missing ids       : {missing}")
print("===========================\n")

for metric in scores:
    print(metric.upper())
    print(f" Precision : {scores[metric]['p']/count:.4f}")
    print(f" Recall    : {scores[metric]['r']/count:.4f}")
    print(f" F1        : {scores[metric]['f']/count:.4f}")
    print()