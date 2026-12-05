# judge_unparsed.py
#
# Experiment 2, sanity check: how often was the judge's reply unreadable
# (no "Semantic: X, Error: Y, Diversity: Z" found)?
# Those pairs have empty scores and are left out of every analysis.
#
# Reads data/judge/judge_<condition>.csv and data/judge/judge_removed.csv.
# Writes results/tables/judge_unparsed.csv: name, pairs, unparsed, unparsed_share
#
# Usage:
#   python tools/judge_unparsed.py

import os

import pandas as pd

JUDGE_DIR = "data/judge"
OUT_FILE = "results/tables/judge_unparsed.csv"

NAMES = []
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        NAMES.append(f"{translator}_{pivot}")
NAMES.append("removed")

rows = []
total_pairs = 0
total_unparsed = 0
for name in NAMES:
    judge_df = pd.read_csv(os.path.join(JUDGE_DIR, f"judge_{name}.csv"))
    unparsed = 0
    for value in judge_df["parsed"]:
        if str(value) != "True":
            unparsed = unparsed + 1
    rows.append({
        "name": name,
        "pairs": len(judge_df),
        "unparsed": unparsed,
        "unparsed_share": round(unparsed / len(judge_df), 4),
    })
    total_pairs = total_pairs + len(judge_df)
    total_unparsed = total_unparsed + unparsed

rows.append({
    "name": "all",
    "pairs": total_pairs,
    "unparsed": total_unparsed,
    "unparsed_share": round(total_unparsed / total_pairs, 4),
})

table = pd.DataFrame(rows)
table.to_csv(OUT_FILE, index=False)
print(table.to_string(index=False))
print("Saved", OUT_FILE)
