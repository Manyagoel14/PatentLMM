"""Score generated descriptions against the Qwen-selected ground truth.

Metrics
-------
BLEU-1, BLEU-2, BLEU-3, BLEU-4, Average BLEU,
ROUGE-1, ROUGE-2, ROUGE-L, METEOR.

The script writes one metrics JSON and updates the shared comparison table.

Usage
-----
    python evaluate.py \\
        --predictions ../BLIP/outputs/blip2_1000.json \\
        --model-name BLIP-2

Add --show-samples 3 to print a few (prediction, reference) pairs and their
ROUGE tokens, which is the quickest way to debug a ROUGE score of 0.
"""

import argparse
import csv
import json
import os
import re

import unicodedata
from collections import Counter

import nltk
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU


DEFAULT_GT = (
    "/home/mg276/PatentLMM/DATASET/aditi/06_qwen_selected_gt.json"
)

TEXT_KEYS = (
    "ground_truth_description",
    "ground_truth",
    "gt",
    "reference",
    "selected_gt",
    "selected_description",
    "qwen_selected",
    "qwen_description",
    "qwen_gt",
    "description",
    "detailed_description",
    "caption",
    "text",
    "output",
    "generated_description",
)

ID_KEYS = ("image_id", "image", "filename", "file_name", "id", "figure_id")

# Max tokens fed to the LCS table (ROUGE-L). The same cap is applied to the
# F1 denominators so the score stays consistent.
LCS_CAP = 1500

METRIC_FIELDS = (
    "BLEU-1",
    "BLEU-2",
    "BLEU-3",
    "BLEU-4",
    "Average BLEU",
    "ROUGE-1",
    "ROUGE-2",
    "ROUGE-L",
    "METEOR",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Common caption evaluation.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument(
        "--gt",
        default=os.environ.get("GT_PATH", DEFAULT_GT),
        help="Qwen-selected ground-truth JSON.",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--results-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"),
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=0,
        help="Print this many (prediction, reference) pairs for debugging.",
    )
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_text(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        pieces = [extract_text(item) for item in value]
        pieces = [piece for piece in pieces if piece]
        return "\n".join(pieces) if pieces else None
    if isinstance(value, dict):
        for key in TEXT_KEYS:
            if key in value:
                text = extract_text(value[key])
                if text:
                    return text
        for nested in value.values():
            text = extract_text(nested)
            if text:
                return text
    return None


def image_keys(image_id):
    base = os.path.basename(str(image_id)).strip()
    stem, _ext = os.path.splitext(base)
    keys = []
    for key in (base, stem, str(image_id).strip()):
        if key and key not in keys:
            keys.append(key)
    return keys


def add_reference(table, image_id, text):
    if not image_id or not text:
        return
    for key in image_keys(image_id):
        table.setdefault(key, text)


def references_from_obj(obj, table, empty):
    if isinstance(obj, list):
        for item in obj:
            references_from_obj(item, table, empty)
        return

    if isinstance(obj, dict):
        image_id = None
        for key in ID_KEYS:
            if key in obj and isinstance(obj[key], str):
                image_id = obj[key]
                break

        if image_id:
            # Use the first known text key present in the record. If it is
            # empty the image has no ground truth: record it as empty and do
            # NOT fall back to other fields (they may be IDs or paths).
            text = None
            for key in TEXT_KEYS:
                if key in obj:
                    text = extract_text(obj[key])
                    break
            if text:
                add_reference(table, image_id, text)
            else:
                for key in image_keys(image_id):
                    empty.add(key)
            return

        # Dict keyed by image id, value is the reference string or a record.
        for key, value in obj.items():
            if isinstance(value, str):
                add_reference(table, key, value.strip())
            elif isinstance(value, (dict, list)):
                nested_text = extract_text(value)
                if nested_text and re.search(r"\.(png|jpg|jpeg|webp)$", str(key), re.I):
                    add_reference(table, key, nested_text)
                else:
                    references_from_obj(value, table, empty)


def load_references(path):
    table = {}
    empty = set()
    references_from_obj(load_json(path), table, empty)
    if not table:
        raise RuntimeError(
            "No ground-truth descriptions were found. "
            f"Check the JSON structure of:\n{path}"
        )
    return table, empty


def load_predictions(path):
    records = load_json(path)
    if isinstance(records, dict):
        records = [
            {"image_id": key, "generated_description": value}
            if isinstance(value, str)
            else {"image_id": key, **value}
            for key, value in records.items()
        ]
    if not isinstance(records, list):
        raise RuntimeError("Predictions JSON must be a list or a dict.")
    return records


def lookup_reference(table, image_id):
    for key in image_keys(image_id):
        if key in table:
            return table[key]
    return None


def ensure_nltk():
    for resource in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
        try:
            nltk.data.find(
                f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}"
            )
        except LookupError:
            nltk.download(resource, quiet=True)


def tokenize(text):
    return nltk.word_tokenize(text.lower())


def corpus_bleu(hypotheses, references):
    scores = {}
    for order in range(1, 5):
        metric = BLEU(max_ngram_order=order, effective_order=True)
        scores[f"BLEU-{order}"] = metric.corpus_score(hypotheses, [references]).score
    scores["Average BLEU"] = sum(scores[f"BLEU-{n}"] for n in range(1, 5)) / 4
    return scores


def rouge_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("<n>", " ")
    return re.findall(r"[a-z0-9]+", text)


def ngrams(tokens, order):
    if len(tokens) < order:
        return []
    return [tuple(tokens[index : index + order]) for index in range(len(tokens) - order + 1)]


def f1_from_counts(overlap, predicted, reference):
    if overlap == 0 or predicted == 0 or reference == 0:
        return 0.0
    precision = overlap / predicted
    recall = overlap / reference
    return 2 * precision * recall / (precision + recall)


def lcs_length(left, right):
    """LCS length over at most LCS_CAP tokens per side."""
    left = left[:LCS_CAP]
    right = right[:LCS_CAP]
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(previous[index] if previous[index] >= current[-1] else current[-1])
        previous = current
    return previous[-1]


def corpus_rouge(hypotheses, references):
    """Corpus ROUGE.

    Counts are pooled across all pairs, then one F1 is computed.
    ROUGE-L uses the same token cap for the LCS and for the F1 denominators.
    """
    overlap_1 = predicted_1 = reference_1 = 0
    overlap_2 = predicted_2 = reference_2 = 0
    lcs_total = lcs_pred = lcs_ref = 0

    for hypothesis, reference in zip(hypotheses, references):
        hyp_tokens = rouge_tokens(hypothesis)
        ref_tokens = rouge_tokens(reference)

        hyp_1 = Counter(hyp_tokens)
        ref_1 = Counter(ref_tokens)
        overlap_1 += sum((hyp_1 & ref_1).values())
        predicted_1 += len(hyp_tokens)
        reference_1 += len(ref_tokens)

        hyp_2 = Counter(ngrams(hyp_tokens, 2))
        ref_2 = Counter(ngrams(ref_tokens, 2))
        overlap_2 += sum((hyp_2 & ref_2).values())
        predicted_2 += max(len(hyp_tokens) - 1, 0)
        reference_2 += max(len(ref_tokens) - 1, 0)

        lcs_total += lcs_length(hyp_tokens, ref_tokens)
        lcs_pred += min(len(hyp_tokens), LCS_CAP)
        lcs_ref += min(len(ref_tokens), LCS_CAP)

    print(
        f"ROUGE word overlap: {overlap_1} shared words "
        f"out of {predicted_1} predicted and {reference_1} reference words"
    )
    if overlap_1 == 0:
        print(
            "WARNING: zero shared words between predictions and references. "
            "Check ID matching and that the reference text is the description "
            "(run with --show-samples 3)."
        )
    return {
        "ROUGE-1": 100 * f1_from_counts(overlap_1, predicted_1, reference_1),
        "ROUGE-2": 100 * f1_from_counts(overlap_2, predicted_2, reference_2),
        "ROUGE-L": 100 * f1_from_counts(lcs_total, lcs_pred, lcs_ref),
    }


def corpus_meteor(hypotheses, references):
    ensure_nltk()
    total = 0.0
    for hypothesis, reference in zip(hypotheses, references):
        total += meteor_score([tokenize(reference)], tokenize(hypothesis))
    return 100 * total / max(len(hypotheses), 1)


def round_metrics(metrics):
    return {key: round(float(value), 4) for key, value in metrics.items()}


def update_comparison_table(results_dir, model_name, metrics, paired):
    os.makedirs(results_dir, exist_ok=True)
    table_path = os.path.join(results_dir, "comparison_table.csv")
    rows = []
    if os.path.isfile(table_path):
        with open(table_path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

    new_row = {"model": model_name, "n": paired}
    new_row.update({field: f"{metrics[field]:.4f}" for field in METRIC_FIELDS if field in metrics})
    rows = [row for row in rows if row.get("model") != model_name]
    rows.append(new_row)
    rows.sort(key=lambda row: row.get("model", ""))

    fieldnames = ["model", "n", *METRIC_FIELDS]
    with open(table_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return table_path


def print_table(table_path):
    with open(table_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return
    headers = list(rows[0].keys())
    widths = {
        header: max(len(header), *(len(row.get(header) or "") for row in rows))
        for header in headers
    }
    line = " | ".join(header.ljust(widths[header]) for header in headers)
    print(line)
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        print(" | ".join((row.get(header) or "").ljust(widths[header]) for header in headers))


def show_samples(hypotheses, refs, count):
    for hypothesis, reference in list(zip(hypotheses, refs))[:count]:
        print("HYP:", hypothesis[:200])
        print("REF:", reference[:200])
        print("HYP tokens:", rouge_tokens(hypothesis)[:15])
        print("REF tokens:", rouge_tokens(reference)[:15])
        print("---")


def main():
    args = parse_args()
    references, empty_refs = load_references(args.gt)
    predictions = load_predictions(args.predictions)

    hypotheses = []
    refs = []
    missing = []
    empty = 0
    no_gt_text = 0

    for record in predictions:
        image_id = record.get("image_id")
        hypothesis = (record.get("generated_description") or "").strip()
        if not image_id:
            continue
        if not hypothesis:
            empty += 1
            continue
        reference = lookup_reference(references, image_id)
        if reference is None:
            if any(key in empty_refs for key in image_keys(image_id)):
                no_gt_text += 1
            else:
                missing.append(image_id)
            continue
        if len(rouge_tokens(reference)) < 3:
            print("WARNING: very short reference for", image_id, "->", reference[:80])
        hypotheses.append(hypothesis)
        refs.append(reference)

    print("=" * 80)
    print("COMMON EVALUATION")
    print("=" * 80)
    print("Model:", args.model_name)
    print("Predictions:", args.predictions)
    print("Ground truth:", args.gt)
    print("Reference entries:", len(references))
    print("Paired examples:", len(hypotheses))
    print("Empty predictions skipped:", empty)
    print("Skipped (image has empty ground truth):", no_gt_text)
    print("Predictions with no matching ID:", len(missing))
    if missing[:10]:
        print("First unmatched ids:")
        for image_id in missing[:10]:
            print(" -", image_id)

    if not hypotheses:
        raise SystemExit("No prediction/ground-truth pairs to score.")

    if args.show_samples > 0:
        print()
        show_samples(hypotheses, refs, args.show_samples)

    metrics = {}
    metrics.update(corpus_bleu(hypotheses, refs))
    metrics.update(corpus_rouge(hypotheses, refs))
    print("Scoring METEOR...")
    metrics["METEOR"] = corpus_meteor(hypotheses, refs)
    metrics = round_metrics(metrics)

    os.makedirs(args.results_dir, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._+-]+", "_", args.model_name)
    metrics_path = os.path.join(args.results_dir, f"{safe_name}_metrics.json")
    payload = {
        "model": args.model_name,
        "n": len(hypotheses),
        "predictions": os.path.abspath(args.predictions),
        "ground_truth": os.path.abspath(args.gt),
        "metrics": metrics,
        "empty_predictions": empty,
        "unmatched_predictions": len(missing),
        "skipped_empty_ground_truth": no_gt_text,
    }
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    table_path = update_comparison_table(
        args.results_dir,
        args.model_name,
        metrics,
        len(hypotheses),
    )

    print()
    for name, value in metrics.items():
        print(f"{name:26} {value:.4f}")
    print()
    print("Metrics JSON:", metrics_path)
    print("Comparison table:", table_path)
    print()
    print_table(table_path)


if __name__ == "__main__":
    main()