# sentiment_bias.py
#
# Experiment 2: is the judge's failure just its sentiment bias?
# Run tools/join_labels.py first.
#
# The judge gives positive sentences higher semantic scores than negative ones,
# whatever the translation quality. If flips were more common in one sentiment,
# that bias alone could push the judge's AUROC up or down. To rule it out, this
# script repeats the AUROC within each dataset sentiment separately (positive
# items only, then negative items only), where the bias can't help or hurt.
#
# Part 1, the bias itself: mean judge scores by dataset sentiment, over every
#   judged TBA version in the 12 filtered files (not just the labeled ones).
# Part 2, AUROC within each sentiment, both comparisons, with a bootstrap 95%
#   range (2,000 resamples), for every score. Same conventions as
#   tools/auroc.py: higher = better translation, error is negated.
#
# Writes:
#   results/tables/judge_sentiment_bias.csv
#   results/tables/auroc_within_sentiment.csv
#
# Usage:
#   python tools/sentiment_bias.py

import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

JOINED_FILE = "data/labels/labeled_scores.csv"
JUDGE_DIR = "data/judge"
BIAS_FILE = "results/tables/judge_sentiment_bias.csv"
AUROC_FILE = "results/tables/auroc_within_sentiment.csv"

BOOTSTRAP_ROUNDS = 2000
SEED = 0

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

COMPARISONS = [
    ("flips vs kept", ["flip"]),
    ("flips + unclear vs kept", ["flip", "unclear"]),
]


def auroc_with_range(is_good, values, rng):
    # Same as in tools/auroc.py.
    auroc = roc_auc_score(is_good, values)
    bootstrap_values = []
    count = len(values)
    for round_number in range(BOOTSTRAP_ROUNDS):
        picks = rng.integers(0, count, count)
        picked_good = is_good[picks]
        if picked_good.all() or not picked_good.any():
            continue
        bootstrap_values.append(roc_auc_score(picked_good, values[picks]))
    low = np.percentile(bootstrap_values, 2.5)
    high = np.percentile(bootstrap_values, 97.5)
    return auroc, low, high


# ---------------------------------------------------------------------------
# Part 1: the judge's sentiment bias, over all judged TBA versions
# ---------------------------------------------------------------------------

all_judge = []
for condition in CONDITIONS:
    judge_df = pd.read_csv(os.path.join(JUDGE_DIR, f"judge_{condition}.csv"))
    judge_df["condition"] = condition
    all_judge.append(judge_df)
all_judge = pd.concat(all_judge)

bias_rows = []
for label, sentiment in [(1, "positive"), (0, "negative")]:
    subset = all_judge[all_judge["label"] == label]
    bias_rows.append({
        "dataset_sentiment": sentiment,
        "pairs": len(subset),
        "mean_semantic": round(subset["semantic"].mean(), 2),
        "mean_error": round(subset["error"].mean(), 2),
        "mean_diversity": round(subset["diversity"].mean(), 2),
        "share_semantic_100": round((subset["semantic"] == 100).mean(), 3),
    })
bias_table = pd.DataFrame(bias_rows)
bias_table.to_csv(BIAS_FILE, index=False)
print("Judge scores by dataset sentiment (all judged TBA versions):")
print(bias_table.to_string(index=False))
print("Saved", BIAS_FILE)
print()

# ---------------------------------------------------------------------------
# Part 2: AUROC within each sentiment
# ---------------------------------------------------------------------------

joined_df = pd.read_csv(JOINED_FILE)
rng = np.random.default_rng(SEED)

rows = []
for sentiment in ["positive", "negative"]:
    sentiment_df = joined_df[joined_df["dataset_sentiment"] == sentiment]
    for comparison_name, bad_outcomes in COMPARISONS:
        for column, shown_name, direction in SCORES:
            use = []
            for index, row in sentiment_df.iterrows():
                in_comparison = row["outcome"] == "kept" or row["outcome"] in bad_outcomes
                has_score = not pd.isna(row[column])
                use.append(in_comparison and has_score)
            subset = sentiment_df[use]

            is_good = (subset["outcome"] == "kept").to_numpy()
            values = (subset[column] * direction).to_numpy()
            auroc, low, high = auroc_with_range(is_good, values, rng)

            rows.append({
                "dataset_sentiment": sentiment,
                "comparison": comparison_name,
                "score": shown_name,
                "items": len(subset),
                "bad_items": int((~is_good).sum()),
                "auroc": round(auroc, 3),
                "low": round(low, 3),
                "high": round(high, 3),
            })

table = pd.DataFrame(rows)
table.to_csv(AUROC_FILE, index=False)
print("AUROC within each dataset sentiment:")
print(table.to_string(index=False))
print("Saved", AUROC_FILE)
