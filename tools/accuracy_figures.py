# accuracy_figures.py
#
# Draws the Experiment 1 figures from results/runs.csv.
# Reads only saved results; trains nothing and needs no GPU.
#
# Writes to results/figures/ (each as .png for viewing and .pdf for LaTeX):
#   learning_curve      test accuracy vs. training fraction for the baseline,
#                       the duplicate control, and the TBA average of each
#                       translator. Two panels: all fractions, and 5-100%
#                       zoomed in (the 1% point squashes the rest).
#   tba_vs_duplicate    paired difference TBA - duplicate at each fraction.
#                       Small dots: every TBA run (6 pivots x 3 seeds per
#                       translator). Big marker: translator mean. Bar: range of
#                       the 3 seed-level means.
#
# Error bars and the "seed-level mean":
#   The 6 pivots of one translator at one seed all share the same baseline
#   and duplicate run, so they are not independent. We first average the
#   6 pivots within each seed, giving 3 seed-level numbers, and the error bar
#   shows the lowest and highest of those 3. For the baseline and duplicate
#   lines, the bar is the lowest and highest of their 3 runs.
#
# Colors are a colorblind-checked palette. Every series also has its own
# marker and line style, so the figures still read in grayscale print.
#
# Usage:
#   python tools/accuracy_figures.py

import os

import matplotlib
matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

RUNS_FILE = "results/runs.csv"
OUT_DIR = "results/figures"

FRACTIONS = [1, 5, 10, 50, 100]
FRACTION_SIZES = {1: 69, 5: 346, 10: 692, 50: 3460, 100: 6920}
SEEDS = [1, 2, 3]
PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]

# Colorblind-checked categorical colors (validated: adjacent pairs pass the
# color-vision-deficiency check). Fixed order: one color per series, always.
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
TEXT = "#333333"
GRID = "#e6e6e6"
ZERO_LINE = "#999999"

# Small, print-friendly text, sized for a CVPR two-column page.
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

os.makedirs(OUT_DIR, exist_ok=True)

runs_df = pd.read_csv(RUNS_FILE)

# Look-up table: (condition, fraction, seed) -> test accuracy in percent.
accuracy = {}
for index, row in runs_df.iterrows():
    accuracy[(row["condition"], row["fraction"], row["seed"])] = row["test_accuracy"] * 100


def mean(values):
    return sum(values) / len(values)


def seed_values(condition, fraction):
    # The 3 accuracies of one condition at one fraction, one per seed.
    values = []
    for seed in SEEDS:
        values.append(accuracy[(condition, fraction, seed)])
    return values


def translator_seed_means(translator, fraction):
    # For each seed, the average accuracy over the 6 pivots of one translator.
    values = []
    for seed in SEEDS:
        pivot_accuracies = []
        for pivot in PIVOTS:
            pivot_accuracies.append(accuracy[(f"{translator}_{pivot}", fraction, seed)])
        values.append(mean(pivot_accuracies))
    return values


def style_axis(axis):
    # Recessive grid and frame, so the data stands out.
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save(figure, name):
    figure.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=300, bbox_inches="tight")
    figure.savefig(os.path.join(OUT_DIR, name + ".pdf"), bbox_inches="tight")
    plt.close(figure)
    print("Saved", os.path.join(OUT_DIR, name + ".png"), "and .pdf")


# ---------------------------------------------------------------------------
# Figure 1: learning curve
# ---------------------------------------------------------------------------

# Each series: (label, color, marker, line style, list of 3 values per fraction).
series = []

baseline_values = []
duplicate_values = []
opus_values = []
google_values = []
for fraction in FRACTIONS:
    baseline_values.append(seed_values("baseline", fraction))
    duplicate_values.append(seed_values("duplicate", fraction))
    opus_values.append(translator_seed_means("opus", fraction))
    google_values.append(translator_seed_means("google", fraction))

series.append(("Baseline", BLUE, "o", "-", baseline_values))
series.append(("Duplicate", ORANGE, "s", "--", duplicate_values))
series.append(("TBA, Opus-MT (mean of 6)", AQUA, "^", "-.", opus_values))
series.append(("TBA, Google (mean of 6)", YELLOW, "D", ":", google_values))

# Shift each series slightly left or right so the error bars don't overlap.
# The x axis is logarithmic, so the shift is a multiplication.
x_shifts = [0.94, 0.98, 1.02, 1.06]

figure, axes = plt.subplots(1, 2, figsize=(6.875, 2.6))

for panel_number in range(2):
    axis = axes[panel_number]
    if panel_number == 0:
        panel_fractions = FRACTIONS
    else:
        panel_fractions = [5, 10, 50, 100]

    for series_number in range(len(series)):
        label, color, marker, line_style, values = series[series_number]
        x_positions = []
        means = []
        lower_errors = []
        upper_errors = []
        for fraction_number in range(len(FRACTIONS)):
            fraction = FRACTIONS[fraction_number]
            if fraction not in panel_fractions:
                continue
            three_values = values[fraction_number]
            average = mean(three_values)
            x_positions.append(fraction * x_shifts[series_number])
            means.append(average)
            lower_errors.append(average - min(three_values))
            upper_errors.append(max(three_values) - average)

        axis.errorbar(
            x_positions, means, yerr=[lower_errors, upper_errors],
            label=label, color=color, marker=marker, markersize=5,
            linestyle=line_style, linewidth=1.5, capsize=2, elinewidth=1,
            markeredgecolor="white", markeredgewidth=0.6,
        )

    axis.set_xscale("log")
    axis.set_xticks(panel_fractions)
    tick_labels = []
    for fraction in panel_fractions:
        tick_labels.append(f"{fraction}%\n({FRACTION_SIZES[fraction]})")
    axis.set_xticklabels(tick_labels)
    axis.minorticks_off()
    axis.set_xlabel("Training fraction (sentences)")
    style_axis(axis)

axes[0].set_ylabel("Test accuracy (%)")
axes[0].set_title("(a) All fractions")
axes[1].set_title("(b) 5-100%, zoomed in")

# One shared legend above both panels.
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
figure.tight_layout()
save(figure, "learning_curve")


# ---------------------------------------------------------------------------
# Figure 2: TBA - duplicate at each fraction
# ---------------------------------------------------------------------------

figure, axis = plt.subplots(figsize=(3.3, 2.6))
axis.axhline(0, color=ZERO_LINE, linewidth=1)

translators = [("opus", "Opus-MT", BLUE, "o", -0.18), ("google", "Google", ORANGE, "s", 0.18)]

for translator, label, color, marker, center_shift in translators:
    mean_x = []
    mean_y = []
    lower_errors = []
    upper_errors = []

    for fraction_number in range(len(FRACTIONS)):
        fraction = FRACTIONS[fraction_number]

        # Small dots: every single TBA run minus its duplicate twin.
        # The 18 dots are spread evenly across a narrow band so they don't stack.
        dot_x = []
        dot_y = []
        dot_number = 0
        for pivot in PIVOTS:
            for seed in SEEDS:
                difference = accuracy[(f"{translator}_{pivot}", fraction, seed)] - accuracy[("duplicate", fraction, seed)]
                spread = (dot_number / 17 - 0.5) * 0.2
                dot_x.append(fraction_number + center_shift + spread)
                dot_y.append(difference)
                dot_number = dot_number + 1
        if fraction_number == 0:
            dot_label = f"{label}, single runs"
        else:
            dot_label = None
        axis.scatter(dot_x, dot_y, s=6, color=color, alpha=0.35, linewidths=0, label=dot_label)

        # Big marker: mean of the 3 seed-level differences; bar: their range.
        seed_differences = []
        tba_seed_means = translator_seed_means(translator, fraction)
        for seed_number in range(len(SEEDS)):
            seed = SEEDS[seed_number]
            seed_differences.append(tba_seed_means[seed_number] - accuracy[("duplicate", fraction, seed)])
        average = mean(seed_differences)
        mean_x.append(fraction_number + center_shift)
        mean_y.append(average)
        lower_errors.append(average - min(seed_differences))
        upper_errors.append(max(seed_differences) - average)

    axis.errorbar(
        mean_x, mean_y, yerr=[lower_errors, upper_errors], label=f"{label}, mean",
        color=color, marker=marker, markersize=6, linestyle="none",
        capsize=2, elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.6,
    )

tick_labels = []
for fraction in FRACTIONS:
    tick_labels.append(f"{fraction}%\n({FRACTION_SIZES[fraction]})")
axis.set_xticks(range(len(FRACTIONS)))
axis.set_xticklabels(tick_labels)
axis.set_xlabel("Training fraction (sentences)")
axis.set_ylabel("TBA - duplicate (accuracy points)")
style_axis(axis)
axis.legend(loc="lower right", frameon=False, ncol=1)
figure.tight_layout()
save(figure, "tba_vs_duplicate")

print("Done.")
