# make_labeling_sheet.py
#
# Experiment 2, part B, step 1: picks the TBA versions to hand-label.
#
# Which TBA versions:
#   - Only ones that changed. TBA versions identical to their original
#     (unchanged = True) count as "no flip" automatically and are not labeled.
#   - 500 picked at random from all changed TBA versions in the 12 filtered
#     files (data/augmented/<translator>_<pivot>.csv), pooled together.
#   Nothing else decides which ones are picked: no judge score, no metric and
#   no classifier. That makes it a fair sample for testing all of them.
#
# Writes two files to data/labels/:
#   to_label.csv   item_id, tba_text, my_label
#                  what you see while labeling: the TBA version only
#   key.csv        item_id, condition, sentence_id, label, text, augmented
#                  the answers; don't open it until labeling is done
#
# Then label with:  python labeling/label_items.py
#
# Usage:
#   python labeling/make_labeling_sheet.py

import os
import random

import pandas as pd

RANDOM_COUNT = 500
SEED = 1

AUGMENTED_DIR = "data/augmented"
OUT_DIR = "data/labels"
SHEET_FILE = "data/labels/to_label.csv"
KEY_FILE = "data/labels/key.csv"

CONDITIONS = []
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        CONDITIONS.append(f"{translator}_{pivot}")

if os.path.exists(SHEET_FILE):
    raise SystemExit(f"{SHEET_FILE} already exists. Move or delete data/labels/ to draw a new sample (this throws away any labels).")
os.makedirs(OUT_DIR, exist_ok=True)

# Collect every changed TBA version from all 12 conditions.
candidates = []
unchanged_count = 0
for condition in CONDITIONS:
    augmented_df = pd.read_csv(os.path.join(AUGMENTED_DIR, f"{condition}.csv"), keep_default_na=False)
    for row in augmented_df.to_dict("records"):
        if str(row["unchanged"]) == "True":
            unchanged_count = unchanged_count + 1
            continue
        candidates.append({
            "condition": condition,
            "sentence_id": row["sentence_id"],
            "label": row["label"],
            "text": row["text"],
            "augmented": row["augmented"],
        })
print(f"Changed TBA versions: {len(candidates)} (skipped {unchanged_count} unchanged ones)")

# Sort first so the draw doesn't depend on file order, then pick with a fixed
# seed and shuffle the picked items.
candidates.sort(key=lambda candidate: (candidate["condition"], candidate["sentence_id"]))
rng = random.Random(SEED)
items = rng.sample(candidates, RANDOM_COUNT)
rng.shuffle(items)

sheet_rows = []
key_rows = []
for number in range(len(items)):
    item = items[number]
    item_id = number + 1
    sheet_rows.append({"item_id": item_id, "tba_text": item["augmented"], "my_label": ""})
    key_rows.append({
        "item_id": item_id,
        "condition": item["condition"],
        "sentence_id": item["sentence_id"],
        "label": item["label"],
        "text": item["text"],
        "augmented": item["augmented"],
    })

pd.DataFrame(sheet_rows).to_csv(SHEET_FILE, index=False)
pd.DataFrame(key_rows).to_csv(KEY_FILE, index=False)

print(f"Random sample: {RANDOM_COUNT} items")
print(f"Saved {SHEET_FILE} (for labeling) and {KEY_FILE} (answers, don't open yet)")
print("Next: python labeling/label_items.py")
