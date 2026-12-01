import json
import re
from nltk.translate.bleu_score import corpus_bleu


# ============================================================
# CONFIG
# ============================================================

PREDICTION_FILE = "results_for_aditi.json"
GROUND_TRUTH_FILE = "DATASET/aditi/06_qwen_selected_gt.json"

MAX_REF_TOKENS = 512


# ============================================================
# LOAD DATA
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

    text = re.sub(
        r"([.,!?;:()\[\]{}])",
        r" \1 ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text.split()


# ============================================================
# MATCH PREDICTIONS WITH GROUND TRUTH
# ============================================================

references = []
hypotheses = []

matched = 0
missing = 0
empty_ground_truth = 0
empty_prediction = 0


for image_id, model_output in predictions.items():

    # --------------------------------------------------------
    # Check if image exists in ground truth
    # --------------------------------------------------------

    if image_id not in ground_truth:
        missing += 1
        continue

    # --------------------------------------------------------
    # Get ground truth description
    # --------------------------------------------------------

    reference_text = ground_truth[image_id]

    # --------------------------------------------------------
    # Exclude empty ground truth
    # --------------------------------------------------------

    if not isinstance(reference_text, str) or not reference_text.strip():
        empty_ground_truth += 1
        continue

    # --------------------------------------------------------
    # Exclude empty prediction
    # --------------------------------------------------------

    if not isinstance(model_output, str) or not model_output.strip():
        empty_prediction += 1
        continue

    # --------------------------------------------------------
    # TOKENIZE
    # --------------------------------------------------------

    reference_tokens = tokenize(reference_text)
    hypothesis_tokens = tokenize(model_output)

    # --------------------------------------------------------
    # PatentLMM paper clips detailed descriptions to 500 tokens
    # --------------------------------------------------------

    reference_tokens = reference_tokens[:MAX_REF_TOKENS]

    # --------------------------------------------------------
    # Skip if tokenization resulted in empty text
    # --------------------------------------------------------

    if len(reference_tokens) == 0:
        empty_ground_truth += 1
        continue

    if len(hypothesis_tokens) == 0:
        empty_prediction += 1
        continue

    # --------------------------------------------------------
    # Add to BLEU evaluation
    # --------------------------------------------------------

    references.append([reference_tokens])
    hypotheses.append(hypothesis_tokens)

    matched += 1


# ============================================================
# RESULTS
# ============================================================

print("=" * 60)
print("PatentLMM BLEU Evaluation")
print("=" * 60)

print(f"Total predictions       : {len(predictions)}")
print(f"Total ground truth      : {len(ground_truth)}")
print(f"Matched samples         : {matched}")
print(f"Missing ground truth    : {missing}")
print(f"Empty ground truth      : {empty_ground_truth}")
print(f"Empty predictions       : {empty_prediction}")


# ============================================================
# VALIDATION
# ============================================================

if matched == 0:
    raise ValueError("No valid matching samples found.")


# ============================================================
# BLEU
# ============================================================

bleu1 = corpus_bleu(
    references,
    hypotheses,
    weights=(1, 0, 0, 0)
)

bleu2 = corpus_bleu(
    references,
    hypotheses,
    weights=(0.5, 0.5, 0, 0)
)

bleu3 = corpus_bleu(
    references,
    hypotheses,
    weights=(1/3, 1/3, 1/3, 0)
)

bleu4 = corpus_bleu(
    references,
    hypotheses,
    weights=(0.25, 0.25, 0.25, 0.25)
)


# ============================================================
# AVERAGE BLEU
# ============================================================

avg_bleu = (
    bleu1 +
    bleu2 +
    bleu3 +
    bleu4
) / 4


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("BLEU RESULTS")
print("-" * 40)

print(f"BLEU-1   : {bleu1 * 100:.2f}")
print(f"BLEU-2   : {bleu2 * 100:.2f}")
print(f"BLEU-3   : {bleu3 * 100:.2f}")
print(f"BLEU-4   : {bleu4 * 100:.2f}")
print(f"Avg BLEU : {avg_bleu * 100:.2f}")

print("=" * 60)
