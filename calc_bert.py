import json
import re
from bert_score import score


# ============================================================
# CONFIG
# ============================================================

PREDICTION_FILE = "results_try3.json"
GROUND_TRUTH_FILE = "DATASET/PatentDesc-355k.json"

MAX_REF_TOKENS = 500


# ============================================================
# LOAD DATA
# ============================================================

with open(PREDICTION_FILE, "r", encoding="utf-8") as f:
    predictions = json.load(f)

with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)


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
# PREPARE PREDICTIONS + REFERENCES
# ============================================================

candidate_texts = []
reference_texts = []

matched = 0
missing = 0


for image_id, model_output in predictions.items():

    # --------------------------------------------------------
    # Match image/patent ID
    # --------------------------------------------------------

    if image_id not in ground_truth:
        missing += 1
        continue

    # --------------------------------------------------------
    # Use detailed description
    # --------------------------------------------------------

    reference_text = ground_truth[image_id].get(
        "detailed_description",
        ""
    )

    if not reference_text or not model_output:
        continue

    # --------------------------------------------------------
    # Clip reference to 500 tokens
    # --------------------------------------------------------

    reference_tokens = tokenize(reference_text)
    reference_tokens = reference_tokens[:MAX_REF_TOKENS]

    reference_text = " ".join(reference_tokens)

    # --------------------------------------------------------
    # Keep model output as generated
    # --------------------------------------------------------

    candidate_text = model_output.strip()

    if not candidate_text or not reference_text:
        continue

    candidate_texts.append(candidate_text)
    reference_texts.append(reference_text)

    matched += 1


# ============================================================
# DATASET INFORMATION
# ============================================================

print("=" * 60)
print("PatentLMM Semantic Similarity - BERTScore")
print("=" * 60)

print(f"Total predictions       : {len(predictions)}")
print(f"Matched samples         : {matched}")
print(f"Missing ground truth    : {missing}")

if matched == 0:
    raise ValueError("No matching samples found.")


# ============================================================
# BERTSCORE
# ============================================================

print("\nCalculating BERTScore...")

P, R, F1 = score(
    candidate_texts,
    reference_texts,

    # Good general-purpose English model
    model_type="roberta-large",

    # BERTScore internally handles tokenization
    lang="en",

    verbose=True
)


# ============================================================
# AVERAGE SCORES
# ============================================================

precision = P.mean().item()
recall = R.mean().item()
f1 = F1.mean().item()


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("BERTScore RESULTS")
print("=" * 60)

print(f"BERTScore Precision : {precision:.4f}")
print(f"BERTScore Recall    : {recall:.4f}")
print(f"BERTScore F1       : {f1:.4f}")

print("\nPercentage:")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1        : {f1 * 100:.2f}%")