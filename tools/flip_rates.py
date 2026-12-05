# flip_rates.py
#
# Experiment 2: how often are TBA versions bad, by your hand labels?
# Run tools/join_labels.py first.
#
# Counts kept / flip / unclear for all 500 items, per translator, and per
# condition. Per condition there are only about 40 items each, so those rates
# are rough; the per-translator rates are the ones to quote.
#
# These rates are for TBA versions that changed. Unchanged TBA versions
# (identical to their original) were never labeled; they can't flip.
#
# Writes results/tables/flip_rates.csv:
#   group, items, kept, flip, unclear, flip_share, bad_share (flip + unclear)
#
# Usage:
#   python tools/flip_rates.py

import pandas as pd

JOINED_FILE = "data/labels/labeled_scores.csv"
OUT_FILE = "results/tables/flip_rates.csv"

joined_df = pd.read_csv(JOINED_FILE)


def count_outcomes(group_name, subset):
    items = len(subset)
    kept = int((subset["outcome"] == "kept").sum())
    flip = int((subset["outcome"] == "flip").sum())
    unclear = int((subset["outcome"] == "unclear").sum())
    return {
        "group": group_name,
        "items": items,
        "kept": kept,
        "flip": flip,
        "unclear": unclear,
        "flip_share": round(flip / items, 3),
        "bad_share": round((flip + unclear) / items, 3),
    }


rows = []
rows.append(count_outcomes("all", joined_df))
for translator in ["opus", "google"]:
    rows.append(count_outcomes(translator, joined_df[joined_df["translator"] == translator]))
for sentiment in ["positive", "negative"]:
    subset = joined_df[joined_df["dataset_sentiment"] == sentiment]
    rows.append(count_outcomes(f"dataset {sentiment}", subset))
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        condition = f"{translator}_{pivot}"
        rows.append(count_outcomes(condition, joined_df[joined_df["condition"] == condition]))

table = pd.DataFrame(rows)
table.to_csv(OUT_FILE, index=False)
print(table.to_string(index=False))
print("Saved", OUT_FILE)
