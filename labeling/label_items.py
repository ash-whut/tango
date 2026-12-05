# label_items.py
#
# Experiment 2, part B, step 2: hand-label the TBA versions in the terminal.
#
# Shows one TBA version at a time, with nothing else (no original, no
# condition, no scores), and asks for its sentiment:
#   p = positive    n = negative    u = unclear (can't tell, nonsense, neutral)
#   b = go back one item            q = save and quit
#
# Every answer is saved to data/labels/to_label.csv right away, so you can quit
# at any time and continue later: it starts at the first unlabeled item.
#
# Judge the TBA text on its own, as if you had never seen the original.
#
# Usage:
#   python labeling/label_items.py

import pandas as pd

SHEET_FILE = "data/labels/to_label.csv"
ANSWERS = {"p": "positive", "n": "negative", "u": "unclear"}

sheet_df = pd.read_csv(SHEET_FILE, keep_default_na=False)
total = len(sheet_df)

# Start at the first item without a label.
position = 0
while position < total and sheet_df.loc[position, "my_label"] != "":
    position = position + 1

print("p = positive, n = negative, u = unclear, b = back, q = quit")
while position < total:
    labeled = 0
    for value in sheet_df["my_label"]:
        if value != "":
            labeled = labeled + 1

    print()
    print(f"[{position + 1} / {total}]  ({labeled} labeled)")
    print("   ", sheet_df.loc[position, "tba_text"])
    if sheet_df.loc[position, "my_label"] != "":
        print("    current label:", sheet_df.loc[position, "my_label"])
    answer = input("  > ").strip().lower()

    if answer == "q":
        break
    if answer == "b":
        if position > 0:
            position = position - 1
        continue
    if answer not in ANSWERS:
        print("  please type p, n, u, b or q")
        continue

    sheet_df.loc[position, "my_label"] = ANSWERS[answer]
    sheet_df.to_csv(SHEET_FILE, index=False)
    position = position + 1

labeled = 0
for value in sheet_df["my_label"]:
    if value != "":
        labeled = labeled + 1
print()
print(f"Saved. {labeled} / {total} labeled.")
if labeled == total:
    print("All done. Don't edit key.csv; the analysis script will join the two files.")
