# auroc.py
#
# Experiment 2, main result: how well does each score tell bad TBA versions
# from good ones, using your hand labels as ground truth?
# Run tools/join_labels.py first.
#
# The measure is AUROC: pick one good and one bad TBA version at random; AUROC
# is the chance the score rates the good one higher.
#   0.5 = no better than guessing, 1.0 = perfect, below 0.5 = points the wrong way.
# Every score is turned so that "higher = better translation" is the intended
# direction: the judge's error score is used as minus error.
#
# Two comparisons:
#   flips vs kept           unclear items left out
#   flips + unclear vs kept unclear items counted as bad too
#
# The 95% range comes from a bootstrap: resample the labeled items with
# replacement 2,000 times, recompute AUROC each time, and take the 2.5th and
# 97.5th percentiles.
#
# Items whose score is missing (3 unreadable judge replies) are left out for
# that score only.
#
# Writes:
#   results/tables/auroc.csv     score, comparison, items, bad_items, auroc, low, high
#   results/figures/auroc.png and .pdf
#
# Usage:
#   python tools/auroc.py

import os

import matplotlib
matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

JOINED_FILE = "data/labels/labeled_scores.csv"
TABLE_FILE = "results/tables/auroc.csv"
FIGURE_DIR = "results/figures"

BOOTSTRAP_ROUNDS = 2000
SEED = 0

# (column, name shown, direction, is it a judge score)
# direction = -1 means "lower is better", so the score is negated.
SCORES = [
    ("semantic", "Judge semantic", 1, True),
    ("error", "Judge error (negated)", -1, True),
    ("diversity", "Judge diversity", 1, True),
    ("bleu", "BLEU", 1, False),
    ("meteor", "METEOR", 1, False),
    ("rouge1_f1", "ROUGE-1 F1", 1, False),
    ("embedding_similarity", "Embedding similarity", 1, False),
]

COMPARISONS = [
    ("flips vs kept", ["flip"]),
    ("flips + unclear vs kept", ["flip", "unclear"]),
]

# Colorblind-checked colors, the same as the Experiment 1 figures.
BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#333333"
GRID = "#e6e6e6"
ZERO_LINE = "#999999"

plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 8
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["axes.edgecolor"] = ZERO_LINE
plt.rcParams["axes.labelcolor"] = TEXT
plt.rcParams["xtick.color"] = TEXT
plt.rcParams["ytick.color"] = TEXT


def auroc_with_range(is_good, values, rng):
    # is_good: array of True (kept) / False (bad); values: the score.
    # Returns the AUROC and its bootstrap 95% range.
    auroc = roc_auc_score(is_good, values)
    bootstrap_values = []
    count = len(values)
    for round_number in range(BOOTSTRAP_ROUNDS):
        picks = rng.integers(0, count, count)
        picked_good = is_good[picks]
        # A resample with only good or only bad items has no AUROC; skip it.
        if picked_good.all() or not picked_good.any():
            continue
        bootstrap_values.append(roc_auc_score(picked_good, values[picks]))
    low = np.percentile(bootstrap_values, 2.5)
    high = np.percentile(bootstrap_values, 97.5)
    return auroc, low, high


joined_df = pd.read_csv(JOINED_FILE)
rng = np.random.default_rng(SEED)

rows = []
for comparison_name, bad_outcomes in COMPARISONS:
    for column, shown_name, direction, is_judge in SCORES:
        # Keep the kept items and the bad items of this comparison, with a score.
        use = []
        for index, row in joined_df.iterrows():
            in_comparison = row["outcome"] == "kept" or row["outcome"] in bad_outcomes
            has_score = not pd.isna(row[column])
            use.append(in_comparison and has_score)
        subset = joined_df[use]

        is_good = (subset["outcome"] == "kept").to_numpy()
        values = (subset[column] * direction).to_numpy()
        auroc, low, high = auroc_with_range(is_good, values, rng)

        rows.append({
            "score": shown_name,
            "comparison": comparison_name,
            "items": len(subset),
            "bad_items": int((~is_good).sum()),
            "auroc": round(auroc, 3),
            "low": round(low, 3),
            "high": round(high, 3),
        })

table = pd.DataFrame(rows)
os.makedirs(os.path.dirname(TABLE_FILE), exist_ok=True)
table.to_csv(TABLE_FILE, index=False)
print(table.to_string(index=False))
print("Saved", TABLE_FILE)


# ---------------------------------------------------------------------------
# Figure: one row per score, dot = AUROC, line = 95% range, dashed line = 0.5
# ---------------------------------------------------------------------------

os.makedirs(FIGURE_DIR, exist_ok=True)
figure, axes = plt.subplots(1, 2, figsize=(6.875, 2.4), sharey=True)

for panel_number in range(len(COMPARISONS)):
    axis = axes[panel_number]
    comparison_name = COMPARISONS[panel_number][0]
    panel_rows = table[table["comparison"] == comparison_name]

    axis.axvline(0.5, color=ZERO_LINE, linewidth=1, linestyle="--")

    # First score at the top.
    for score_number in range(len(SCORES)):
        column, shown_name, direction, is_judge = SCORES[score_number]
        row = panel_rows[panel_rows["score"] == shown_name].iloc[0]
        y_position = len(SCORES) - 1 - score_number
        if is_judge:
            color = ORANGE
            marker = "s"
        else:
            color = BLUE
            marker = "o"
        axis.plot([row["low"], row["high"]], [y_position, y_position], color=color, linewidth=2,
                  solid_capstyle="round")
        axis.plot(row["auroc"], y_position, marker=marker, markersize=6, color=color,
                  markeredgecolor="white", markeredgewidth=0.8, linestyle="none")

    first_row = panel_rows.iloc[0]
    axis.set_title(f"({'ab'[panel_number]}) {comparison_name.capitalize()} "
                   f"({first_row['bad_items']} bad, {first_row['items'] - first_row['bad_items']} kept)")
    axis.set_xlim(0.3, 0.9)
    axis.set_xlabel("AUROC (0.5 = guessing)")
    axis.grid(True, axis="x", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

tick_names = []
for column, shown_name, direction, is_judge in SCORES:
    tick_names.append(shown_name)
tick_names.reverse()
axes[0].set_yticks(range(len(SCORES)))
axes[0].set_yticklabels(tick_names)

# Legend: what the two colors mean.
judge_handle = plt.Line2D([], [], color=ORANGE, marker="s", markersize=6, linewidth=2,
                          markeredgecolor="white", label="TANGO's Llama judge")
metric_handle = plt.Line2D([], [], color=BLUE, marker="o", markersize=6, linewidth=2,
                           markeredgecolor="white", label="Reference metrics")
figure.legend(handles=[judge_handle, metric_handle], loc="upper center", ncol=2, frameon=False,
              bbox_to_anchor=(0.55, 1.07))
figure.tight_layout()

for extension in ["png", "pdf"]:
    path = os.path.join(FIGURE_DIR, f"auroc.{extension}")
    if extension == "png":
        figure.savefig(path, dpi=300, bbox_inches="tight")
    else:
        figure.savefig(path, bbox_inches="tight")
    print("Saved", path)
plt.close(figure)
