# epoch_curves.py
#
# Draws the training curves of all 210 Experiment 1 runs in one figure, from
# the per-epoch logs that training/train_classifier.py wrote to results/epoch_logs/.
# Reads only saved logs; trains nothing and needs no GPU.
#
# Layout: 2 rows x 5 columns.
#   rows     validation loss, validation accuracy
#   columns  the 5 training fractions (1, 5, 10, 50, 100%)
# Four figures: all seeds together (42 lines per panel: 14 conditions x
# 3 seeds), then one per seed (14 lines per panel).
# Each line stops at the run's best epoch: the one with the lowest validation
# loss, whose weights were kept and tested. The epochs after it (when early
# stopping waited 2 epochs for an improvement that didn't come) were thrown
# away by training/train_classifier.py, so they are not drawn. Runs that kept epoch 1
# (most runs at 50% and 100%) have a single point. A dot marks every run's
# kept epoch, so those runs show as a dot only.
#
# Only validation curves are shown. (Training loss is in the logs too;
# training accuracy is not logged by training/train_classifier.py.)
#
# Colors are the same as the learning-curve figure:
#   baseline, duplicate, TBA with Opus-MT (6 pivots), TBA with Google (6 pivots)
#
# Writes to results/figures/ (each as .png and .pdf):
#   epoch_curves         all seeds together
#   epoch_curves_seed1   seed 1 only (same for seed2, seed3)
#
# Usage:
#   python tools/epoch_curves.py

import os

import matplotlib
matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

LOG_DIR = "results/epoch_logs"
OUT_DIR = "results/figures"

FRACTIONS = [1, 5, 10, 50, 100]
FRACTION_SIZES = {1: 69, 5: 346, 10: 692, 50: 3460, 100: 6920}

# (column in the log, row title)
MEASURES = [
    ("validation_loss", "Validation loss"),
    ("validation_accuracy", "Validation accuracy"),
]

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
TEXT = "#333333"
GRID = "#e6e6e6"
FRAME = "#999999"

# group -> (color, line width, transparency, legend name)
# TBA groups are drawn first and lighter (36 lines per panel); baseline and
# duplicate (3 lines each) are drawn last, on top.
GROUPS = {
    "opus": (AQUA, 0.7, 0.45, "TBA, Opus-MT (6 pivots)"),
    "google": (YELLOW, 0.7, 0.45, "TBA, Google (6 pivots)"),
    "duplicate": (ORANGE, 1.2, 0.9, "Duplicate"),
    "baseline": (BLUE, 1.2, 0.9, "Baseline"),
}
DRAW_ORDER = ["opus", "google", "duplicate", "baseline"]

plt.rcParams["font.size"] = 7
plt.rcParams["axes.titlesize"] = 7
plt.rcParams["axes.labelsize"] = 7
plt.rcParams["legend.fontsize"] = 7
plt.rcParams["xtick.labelsize"] = 6
plt.rcParams["ytick.labelsize"] = 6
plt.rcParams["axes.edgecolor"] = FRAME
plt.rcParams["axes.labelcolor"] = TEXT
plt.rcParams["xtick.color"] = TEXT
plt.rcParams["ytick.color"] = TEXT

# ---------------------------------------------------------------------------
# Read every log. File names look like opus_ar_p1_s2.csv:
#   condition = opus_ar, fraction = 1, seed = 2
# ---------------------------------------------------------------------------

logs = []
for file_name in sorted(os.listdir(LOG_DIR)):
    if not file_name.endswith(".csv"):
        continue
    run_name = file_name[:-len(".csv")]
    condition, fraction_part, seed_part = run_name.rsplit("_", 2)
    fraction = int(fraction_part[1:])   # "p1" -> 1
    seed = int(seed_part[1:])           # "s2" -> 2

    if condition.startswith("opus_"):
        group = "opus"
    elif condition.startswith("google_"):
        group = "google"
    else:
        group = condition   # baseline or duplicate

    log_df = pd.read_csv(os.path.join(LOG_DIR, file_name))

    # Keep the epochs up to the best one: the last epoch marked improved.
    best_epoch = 0
    for index, row in log_df.iterrows():
        if str(row["improved"]) == "True":
            best_epoch = row["epoch"]
    log_df = log_df[log_df["epoch"] <= best_epoch]

    logs.append({"group": group, "fraction": fraction, "seed": seed, "log": log_df})

print(f"Read {len(logs)} epoch logs from {LOG_DIR}")

# ---------------------------------------------------------------------------
# Draw
# ---------------------------------------------------------------------------

# One figure for all seeds together, then one figure per seed.
SEED_CHOICES = ["all", 1, 2, 3]

os.makedirs(OUT_DIR, exist_ok=True)
for seed_choice in SEED_CHOICES:
    figure, axes = plt.subplots(len(MEASURES), len(FRACTIONS), figsize=(6.875, 3.2), sharex=True)

    for row_number in range(len(MEASURES)):
        column_name, row_title = MEASURES[row_number]
        for column_number in range(len(FRACTIONS)):
            fraction = FRACTIONS[column_number]
            axis = axes[row_number][column_number]

            for group in DRAW_ORDER:
                color, line_width, transparency, legend_name = GROUPS[group]
                for run in logs:
                    if run["group"] != group or run["fraction"] != fraction:
                        continue
                    if seed_choice != "all" and run["seed"] != seed_choice:
                        continue
                    axis.plot(run["log"]["epoch"], run["log"][column_name], color=color,
                              linewidth=line_width, alpha=transparency)
                    # A dot at the kept (tested) epoch. Runs whose best epoch was
                    # epoch 1 have no line, only this dot.
                    last_row = run["log"].iloc[-1]
                    axis.plot(last_row["epoch"], last_row[column_name], marker="o", markersize=2.5,
                              color=color, alpha=transparency, markeredgewidth=0, linestyle="none")

            axis.set_xticks([1, 4, 7, 10])
            axis.grid(True, color=GRID, linewidth=0.5)
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

            if row_number == 0:
                axis.set_title(f"{fraction}% ({FRACTION_SIZES[fraction]} sentences)")
            if row_number == len(MEASURES) - 1:
                axis.set_xlabel("Epoch")
            if column_number == 0:
                axis.set_ylabel(row_title)

    # One legend above everything.
    legend_handles = []
    for group in ["baseline", "duplicate", "opus", "google"]:
        color, line_width, transparency, legend_name = GROUPS[group]
        legend_handles.append(plt.Line2D([], [], color=color, linewidth=1.5, label=legend_name))
    figure.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    if seed_choice == "all":
        figure_title = "All seeds (1, 2, 3)"
        file_name = "epoch_curves"
    else:
        figure_title = f"Seed {seed_choice}"
        file_name = f"epoch_curves_seed{seed_choice}"
    figure.tight_layout()
    # Title added after the layout, so the layout doesn't leave a gap for it.
    figure.suptitle(figure_title, y=1.11, fontsize=8)

    for extension in ["png", "pdf"]:
        path = os.path.join(OUT_DIR, f"{file_name}.{extension}")
        if extension == "png":
            figure.savefig(path, dpi=300, bbox_inches="tight")
        else:
            figure.savefig(path, bbox_inches="tight")
        print("Saved", path)
    plt.close(figure)
