
import json
import re
from nltk.translate.meteor_score import meteor_score


# ============================================================
# CONFIG
# ============================================================

PREDICTION_FILE = "results_for_aditi.json"
GROUND_TRUTH_FILE = "DATASET/aditi/06_qwen_selected_gt.json"

MAX_REF_TOKENS = 500


# ============================================================
# LOAD FILES
# ============================================================

with open(PREDICTION_FILE, "r", encoding="utf-8") as f:
    predictions = json.load(f)

with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
    ground_truth_data = json.load(f)


# ============================================================
# CONVERT GROUND TRUTH LIST INTO DICTIONARY
# ============================================================

ground_truth = {}

for item in ground_truth_data:

    image_id = item.get("image_id")
    description = item.get("ground_truth_description", "")

    if image_id:
        ground_truth[image_id] = description


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):
    text = text.lower()

    # Separate punctuation
    text = re.sub(
        r"([.,!?;:()\[\]{}])",
        r" \1 ",
        text
    )

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text.split()


# ============================================================
# CALCULATE METEOR
# ============================================================

scores = []

matched = 0
missing = 0
skipped = 0


for image_id, model_output in predictions.items():

    # --------------------------------------------------------
    # Match prediction with ground truth
    # --------------------------------------------------------

    if image_id not in ground_truth:
        missing += 1
        continue

    # --------------------------------------------------------
    # Get ground truth description
    # --------------------------------------------------------

    reference_text = ground_truth[image_id]

    if (
        not isinstance(reference_text, str)
        or not reference_text.strip()
        or not isinstance(model_output, str)
        or not model_output.strip()
    ):
        skipped += 1
        continue

    # --------------------------------------------------------
    # Tokenize
    # --------------------------------------------------------

    reference_tokens = tokenize(reference_text)
    hypothesis_tokens = tokenize(model_output)

    # --------------------------------------------------------
    # PatentLMM evaluation:
    # clip detailed description to 500 tokens
    # --------------------------------------------------------

    reference_tokens = reference_tokens[:MAX_REF_TOKENS]

    if len(reference_tokens) == 0 or len(hypothesis_tokens) == 0:
        skipped += 1
        continue

    # --------------------------------------------------------
    # NLTK METEOR
    #
    # meteor_score expects:
    #   references = list of reference token lists
    #   hypothesis = token list
    # --------------------------------------------------------

    score = meteor_score(
        [reference_tokens],
        hypothesis_tokens
    )

    scores.append(score)

    matched += 1


# ============================================================
# RESULTS
# ============================================================

print("=" * 60)
print("PatentLMM METEOR Evaluation")
print("=" * 60)

print(f"Total predictions       : {len(predictions)}")
print(f"Total ground truth      : {len(ground_truth)}")
print(f"Matched samples         : {matched}")
print(f"Missing ground truth    : {missing}")
print(f"Skipped samples         : {skipped}")


if matched == 0:
    raise ValueError("No matching samples found.")


# ============================================================
# AVERAGE METEOR
# ============================================================

average_meteor = sum(scores) / len(scores)


print("\nMETEOR RESULTS")
print("-" * 40)

print(f"METEOR : {average_meteor:.4f}")
print(f"METEOR : {average_meteor * 100:.2f}")

print("=" * 60)
