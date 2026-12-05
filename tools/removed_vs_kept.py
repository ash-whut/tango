# removed_vs_kept.py
#
# Experiment 2, known-bad check: do the scores notice the junk TBA versions
# that dataset/remove_junk_copies.py threw out (no letters, or over 2.5x too long)?
# No hand labels needed: these rows are bad by construction.
#
# Three groups of TBA versions:
#   kept          every TBA version in the 12 filtered files
#   junk          removed because this TBA version itself was junk
#   paired only   removed only because the other translator's version of the
#                 same sentence was junk; these are usually fine, so they are
#                 shown separately and left out of the AUROC
#
# For each score: the mean in each group, and the AUROC for telling kept from
# junk (higher = better translation; error is negated). The judge's share of
# perfect semantic scores (100) is reported too.
# No bootstrap here: with about 80,000 kept and 700 junk rows the range is tiny.
#
# Reads data/judge/judge_<condition>.csv, data/judge/judge_removed.csv,
# data/metrics/metrics_<condition>.csv and data/metrics/metrics_removed.csv.
#
# Writes results/tables/removed_vs_kept.csv
#
# Usage:
#   python tools/removed_vs_kept.py

import os

import pandas as pd
from sklearn.metrics import roc_auc_score

JUDGE_DIR = "data/judge"
METRICS_DIR = "data/metrics"
OUT_FILE = "results/tables/removed_vs_kept.csv"

CONDITIONS = []
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        CONDITIONS.append(f"{translator}_{pivot}")

# (column, name shown, direction)
SCORES = [
    ("semantic", "Judge semantic", 1),
    ("error", "Judge error (negated)", -1),
    ("diversity", "Judge diversity", 1),
    ("bleu", "BLEU", 1),
    ("meteor", "METEOR", 1),
    ("rouge1_f1", "ROUGE-1 F1", 1),
    ("embedding_similarity", "Embedding similarity", 1),
]

# Kept rows: join judge and metric files of each condition on sentence_id.
kept_parts = []
for condition in CONDITIONS:
    judge_df = pd.read_csv(os.path.join(JUDGE_DIR, f"judge_{condition}.csv"))
    metrics_df = pd.read_csv(os.path.join(METRICS_DIR, f"metrics_{condition}.csv"))
    judge_df = judge_df[["sentence_id", "semantic", "error", "diversity"]]
    metrics_df = metrics_df[["sentence_id", "bleu", "meteor", "rouge1_f1", "embedding_similarity"]]
    kept_parts.append(judge_df.merge(metrics_df, on="sentence_id"))
kept_df = pd.concat(kept_parts)

# Removed rows: join on translator, pivot and sentence_id.
judge_removed = pd.read_csv(os.path.join(JUDGE_DIR, "judge_removed.csv"), keep_default_na=False,
                            na_values=[""])
metrics_removed = pd.read_csv(os.path.join(METRICS_DIR, "metrics_removed.csv"), keep_default_na=False,
                              na_values=[""])
judge_removed = judge_removed[["translator", "pivot", "sentence_id", "reason", "semantic", "error", "diversity"]]
metrics_removed = metrics_removed[["translator", "pivot", "sentence_id", "bleu", "meteor", "rouge1_f1",
                                   "embedding_similarity"]]
removed_df = judge_removed.merge(metrics_removed, on=["translator", "pivot", "sentence_id"])

is_paired = removed_df["reason"].str.startswith("paired")
junk_df = removed_df[~is_paired]
paired_df = removed_df[is_paired]
print(f"Kept: {len(kept_df)}   junk: {len(junk_df)}   paired only: {len(paired_df)}")

rows = []
for column, shown_name, direction in SCORES:
    kept_values = kept_df[column].dropna()
    junk_values = junk_df[column].dropna()
    paired_values = paired_df[column].dropna()

    # AUROC: kept = good (True), junk = bad (False).
    is_good = [True] * len(kept_values) + [False] * len(junk_values)
    values = list(kept_values * direction) + list(junk_values * direction)
    auroc = roc_auc_score(is_good, values)

    rows.append({
        "score": shown_name,
        "mean_kept": round(kept_values.mean(), 3),
        "mean_junk": round(junk_values.mean(), 3),
        "mean_paired_only": round(paired_values.mean(), 3),
        "auroc_kept_vs_junk": round(auroc, 3),
        "kept_rows": len(kept_values),
        "junk_rows": len(junk_values),
    })

table = pd.DataFrame(rows)
table.to_csv(OUT_FILE, index=False)
print(table.to_string(index=False))

# The judge's perfect scores.
kept_share = (kept_df["semantic"] == 100).mean()
junk_share = (junk_df["semantic"] == 100).mean()
print()
print(f"Judge semantic = 100: {kept_share:.1%} of kept rows, {junk_share:.1%} of junk rows")
print("Saved", OUT_FILE)
