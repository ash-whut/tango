# condition_level.py
#
# Experiment 2, condition level: at 1%, the only fraction where TBA quality
# changed Experiment 1's results, do the conditions the scores rate worst also
# do worst against the duplicate control?
# Run tools/accuracy_tables.py and tools/join_labels.py first.
#
# For each of the 12 conditions:
#   mean of each score over all its TBA versions (judge and metric files)
#   bad_share_labeled   share of your labeled items that were flip or unclear
#                       (about 40 items per condition, so rough)
#   gain_vs_duplicate_1 TBA - duplicate test accuracy at 1% (Experiment 1)
# Then the Spearman rank correlation of each column with gain_vs_duplicate_1.
# Only 12 points: descriptive, not a test.
#
# Writes:
#   results/tables/condition_level_1pct.csv
#   results/tables/condition_level_1pct_spearman.csv
#   results/figures/condition_level_1pct.png and .pdf
#     three panels: judge semantic, embedding similarity, and the hand-labeled
#     bad share, each against TBA - duplicate at 1%. Color = translator,
#     shape = pivot language.
#
# Usage:
#   python tools/condition_level.py

import os

import matplotlib
matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

JUDGE_DIR = "data/judge"
METRICS_DIR = "data/metrics"
JOINED_FILE = "data/labels/labeled_scores.csv"
GAIN_FILE = "results/tables/gain_vs_duplicate.csv"
TABLE_FILE = "results/tables/condition_level_1pct.csv"
SPEARMAN_FILE = "results/tables/condition_level_1pct_spearman.csv"
FIGURE_DIR = "results/figures"

PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
TRANSLATORS = ["opus", "google"]
SCORE_COLUMNS = ["semantic", "error", "diversity", "bleu", "meteor", "rouge1_f1", "embedding_similarity"]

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

gain_df = pd.read_csv(GAIN_FILE).set_index("condition")
joined_df = pd.read_csv(JOINED_FILE)

rows = []
for translator in TRANSLATORS:
    for pivot in PIVOTS:
        condition = f"{translator}_{pivot}"
        judge_df = pd.read_csv(os.path.join(JUDGE_DIR, f"judge_{condition}.csv"))
        metrics_df = pd.read_csv(os.path.join(METRICS_DIR, f"metrics_{condition}.csv"))

        row = {"condition": condition, "translator": translator, "pivot": pivot}
        for column in ["semantic", "error", "diversity"]:
            row[column] = round(judge_df[column].mean(), 3)
        for column in ["bleu", "meteor", "rouge1_f1", "embedding_similarity"]:
            row[column] = round(metrics_df[column].mean(), 3)

        labeled = joined_df[joined_df["condition"] == condition]
        bad = (labeled["outcome"] != "kept").sum()
        row["labeled_items"] = len(labeled)
        row["bad_share_labeled"] = round(bad / len(labeled), 3)

        row["gain_vs_duplicate_1"] = gain_df.loc[condition, "1%"]
        rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(TABLE_FILE, index=False)
print(table.to_string(index=False))
print("Saved", TABLE_FILE)
print()

# Spearman correlation of each column with the 1% gain over duplicate.
spearman_rows = []
for column in SCORE_COLUMNS + ["bad_share_labeled"]:
    correlation = table[column].corr(table["gain_vs_duplicate_1"], method="spearman")
    spearman_rows.append({"column": column, "spearman_with_gain_vs_duplicate_1": round(correlation, 3)})
spearman_table = pd.DataFrame(spearman_rows)
spearman_table.to_csv(SPEARMAN_FILE, index=False)
print("Spearman correlation with TBA - duplicate at 1% (12 conditions):")
print(spearman_table.to_string(index=False))
print("Saved", SPEARMAN_FILE)

# ---------------------------------------------------------------------------
# Figure: three scatter panels, one point per condition.
# Color = translator, shape = pivot language.
# ---------------------------------------------------------------------------

PIVOT_SHAPES = {
    "de": ("o", "German"),
    "fr": ("s", "French"),
    "zh": ("^", "Chinese"),
    "hu": ("D", "Hungarian"),
    "ar": ("v", "Arabic"),
    "ml": ("P", "Malayalam"),
}
TRANSLATOR_COLORS = {
    "opus": (BLUE, "Opus-MT"),
    "google": (ORANGE, "Google"),
}
LEGEND_GRAY = "#777777"

PANELS = [
    ("semantic", "Mean judge semantic score"),
    ("embedding_similarity", "Mean embedding similarity"),
    ("bad_share_labeled", "Hand-labeled bad share"),
]

os.makedirs(FIGURE_DIR, exist_ok=True)
figure, axes = plt.subplots(1, 3, figsize=(6.875, 2.6), sharey=True)

for panel_number in range(len(PANELS)):
    axis = axes[panel_number]
    column, x_label = PANELS[panel_number]
    axis.axhline(0, color=ZERO_LINE, linewidth=1)

    # Google first, so Opus-MT points sit on top where two points overlap.
    google_then_opus = pd.concat([table[table["translator"] == "google"], table[table["translator"] == "opus"]])
    for index, point in google_then_opus.iterrows():
        color = TRANSLATOR_COLORS[point["translator"]][0]
        marker = PIVOT_SHAPES[point["pivot"]][0]
        axis.plot(point[column], point["gain_vs_duplicate_1"], marker=marker, markersize=6,
                  color=color, markeredgecolor="white", markeredgewidth=0.6, alpha=0.9,
                  linestyle="none")

    rho = spearman_table[spearman_table["column"] == column].iloc[0, 1]
    axis.set_title(f"Spearman {rho:.2f}")
    axis.set_xlabel(x_label)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

axes[0].set_ylabel("TBA - duplicate at 1%\n(accuracy points)")

# One legend above the panels: the two translator colors, then the six shapes
# (drawn in gray, since shape alone means the pivot).
legend_handles = []
for translator in TRANSLATORS:
    color, name = TRANSLATOR_COLORS[translator]
    legend_handles.append(plt.Line2D([], [], marker="o", markersize=6, color=color,
                                     markeredgecolor="white", linestyle="none", label=name))
for pivot in PIVOTS:
    marker, name = PIVOT_SHAPES[pivot]
    legend_handles.append(plt.Line2D([], [], marker=marker, markersize=6, color=LEGEND_GRAY,
                                     markeredgecolor="white", linestyle="none", label=name))
figure.legend(handles=legend_handles, loc="upper center", ncol=8, frameon=False,
              bbox_to_anchor=(0.5, 1.09), handletextpad=0.2, columnspacing=1.0)
figure.tight_layout()

for extension in ["png", "pdf"]:
    path = os.path.join(FIGURE_DIR, f"condition_level_1pct.{extension}")
    if extension == "png":
        figure.savefig(path, dpi=300, bbox_inches="tight")
    else:
        figure.savefig(path, bbox_inches="tight")
    print("Saved", path)
plt.close(figure)
