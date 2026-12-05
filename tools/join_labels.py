# join_labels.py
#
# Experiment 2, analysis step 1: puts the hand labels and every score for the
# same TBA version into one table. Run this once after labeling is done; the
# other analysis scripts in tools/ read the file it writes.
#
# Reads:
#   data/labels/to_label.csv           your labels (item_id, tba_text, my_label)
#   data/labels/key.csv                which TBA version each item is
#   data/judge/judge_<condition>.csv   Llama judge scores
#   data/metrics/metrics_<condition>.csv  BLEU, METEOR, ROUGE-1 F1, embedding similarity
#
# Writes data/labels/labeled_scores.csv, one row per labeled item:
#   item_id, condition, translator, pivot, sentence_id,
#   dataset_sentiment   the original sentence's SST label (positive / negative)
#   my_label            your label of the TBA version (positive / negative / unclear)
#   outcome             kept    = your label matches the dataset label
#                       flip    = your label is the opposite sentiment
#                       unclear = you marked it unclear
#   semantic, error, diversity, parsed   (judge; empty if the reply was unreadable)
#   bleu, meteor, rouge1_f1, embedding_similarity
#   text, augmented
#
# Usage:
#   python tools/join_labels.py

import os

import pandas as pd

SHEET_FILE = "data/labels/to_label.csv"
KEY_FILE = "data/labels/key.csv"
JUDGE_DIR = "data/judge"
METRICS_DIR = "data/metrics"
OUT_FILE = "data/labels/labeled_scores.csv"

sheet_df = pd.read_csv(SHEET_FILE, keep_default_na=False)
key_df = pd.read_csv(KEY_FILE, keep_default_na=False)

unlabeled = 0
for value in sheet_df["my_label"]:
    if value == "":
        unlabeled = unlabeled + 1
if unlabeled > 0:
    raise SystemExit(f"{unlabeled} items are not labeled yet. Finish with labeling/label_items.py first.")

# item_id -> your label
my_labels = {}
for row in sheet_df.to_dict("records"):
    my_labels[row["item_id"]] = row["my_label"]

# Load the judge and metric scores of every condition that appears in the key,
# as look-up tables: (condition, sentence_id) -> row.
judge_rows = {}
metric_rows = {}
for condition in sorted(key_df["condition"].unique()):
    judge_df = pd.read_csv(os.path.join(JUDGE_DIR, f"judge_{condition}.csv"))
    for row in judge_df.to_dict("records"):
        judge_rows[(condition, row["sentence_id"])] = row
    metrics_df = pd.read_csv(os.path.join(METRICS_DIR, f"metrics_{condition}.csv"))
    for row in metrics_df.to_dict("records"):
        metric_rows[(condition, row["sentence_id"])] = row

rows = []
for row in key_df.to_dict("records"):
    condition = row["condition"]
    sentence_id = int(row["sentence_id"])
    translator, pivot = condition.split("_")

    if int(row["label"]) == 1:
        dataset_sentiment = "positive"
    else:
        dataset_sentiment = "negative"

    my_label = my_labels[row["item_id"]]
    if my_label == "unclear":
        outcome = "unclear"
    elif my_label == dataset_sentiment:
        outcome = "kept"
    else:
        outcome = "flip"

    judge = judge_rows[(condition, sentence_id)]
    metrics = metric_rows[(condition, sentence_id)]

    rows.append({
        "item_id": row["item_id"],
        "condition": condition,
        "translator": translator,
        "pivot": pivot,
        "sentence_id": sentence_id,
        "dataset_sentiment": dataset_sentiment,
        "my_label": my_label,
        "outcome": outcome,
        "semantic": judge["semantic"],
        "error": judge["error"],
        "diversity": judge["diversity"],
        "parsed": judge["parsed"],
        "bleu": metrics["bleu"],
        "meteor": metrics["meteor"],
        "rouge1_f1": metrics["rouge1_f1"],
        "embedding_similarity": metrics["embedding_similarity"],
        "text": row["text"],
        "augmented": row["augmented"],
    })

joined_df = pd.DataFrame(rows)
joined_df.to_csv(OUT_FILE, index=False)

print(f"Joined {len(joined_df)} labeled items")
print(joined_df["outcome"].value_counts().to_string())
print("Saved", OUT_FILE)
