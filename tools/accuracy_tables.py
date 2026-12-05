# accuracy_tables.py
#
# Builds the Experiment 1 tables from results/runs.csv.
# Reads only saved results; trains nothing and needs no GPU.
#
# Writes to results/tables/:
#   accuracy_mean.csv        mean test accuracy (%) per condition and fraction
#   accuracy_std.csv         spread (standard deviation over the 3 seeds)
#   macro_f1_mean.csv        mean test macro F1 (%) per condition and fraction
#   gain_vs_baseline.csv     mean paired gain over the baseline (points)
#   gain_vs_duplicate.csv    mean paired gain over the duplicate control (points)
#   pooled_summary.csv       per fraction: all 12 TBA conditions pooled,
#                            and Opus-MT / Google separately
#
# "Paired" means each run is compared with the baseline (or duplicate) run that
# has the same fraction and seed, so both trained on the same original
# sentences with the same starting weights. The gain is averaged over the
# 3 seeds.
#
# Usage:
#   python tools/accuracy_tables.py

import os

import pandas as pd

RUNS_FILE = "results/runs.csv"
OUT_DIR = "results/tables"

FRACTIONS = [1, 5, 10, 50, 100]
SEEDS = [1, 2, 3]
PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
TRANSLATORS = ["opus", "google"]

# Rows in the order they should appear in every table.
CONDITIONS = ["baseline", "duplicate"]
for translator in TRANSLATORS:
    for pivot in PIVOTS:
        CONDITIONS.append(f"{translator}_{pivot}")
TBA_CONDITIONS = CONDITIONS[2:]

os.makedirs(OUT_DIR, exist_ok=True)

runs_df = pd.read_csv(RUNS_FILE)
print("Runs found:", len(runs_df))

# Look-up tables: (condition, fraction, seed) -> score in percent.
accuracy = {}
macro_f1 = {}
for index, row in runs_df.iterrows():
    key = (row["condition"], row["fraction"], row["seed"])
    accuracy[key] = row["test_accuracy"] * 100
    macro_f1[key] = row["test_macro_f1"] * 100

# Check that every run is there before building anything.
missing = []
for condition in CONDITIONS:
    for fraction in FRACTIONS:
        for seed in SEEDS:
            if (condition, fraction, seed) not in accuracy:
                missing.append(f"{condition}_p{fraction}_s{seed}")
if len(missing) > 0:
    print("Missing runs:", missing)
    raise SystemExit("Finish the missing runs first.")


def mean(values):
    return sum(values) / len(values)


def std(values):
    # Sample standard deviation (divides by n - 1), as pandas does.
    average = mean(values)
    squared = 0.0
    for value in values:
        squared = squared + (value - average) ** 2
    return (squared / (len(values) - 1)) ** 0.5


# ---------------------------------------------------------------------------
# 1. Accuracy and macro F1: mean and spread over seeds
# ---------------------------------------------------------------------------

accuracy_mean_rows = []
accuracy_std_rows = []
macro_f1_rows = []
for condition in CONDITIONS:
    mean_row = {"condition": condition}
    std_row = {"condition": condition}
    f1_row = {"condition": condition}
    for fraction in FRACTIONS:
        accuracies = []
        f1s = []
        for seed in SEEDS:
            accuracies.append(accuracy[(condition, fraction, seed)])
            f1s.append(macro_f1[(condition, fraction, seed)])
        mean_row[f"{fraction}%"] = round(mean(accuracies), 2)
        std_row[f"{fraction}%"] = round(std(accuracies), 2)
        f1_row[f"{fraction}%"] = round(mean(f1s), 2)
    accuracy_mean_rows.append(mean_row)
    accuracy_std_rows.append(std_row)
    macro_f1_rows.append(f1_row)

accuracy_mean_df = pd.DataFrame(accuracy_mean_rows)
accuracy_std_df = pd.DataFrame(accuracy_std_rows)
macro_f1_df = pd.DataFrame(macro_f1_rows)


# ---------------------------------------------------------------------------
# 2. Paired gains over the baseline and over the duplicate control
# ---------------------------------------------------------------------------

gain_baseline_rows = []
gain_duplicate_rows = []
for condition in CONDITIONS:
    baseline_row = {"condition": condition}
    duplicate_row = {"condition": condition}
    for fraction in FRACTIONS:
        gains_over_baseline = []
        gains_over_duplicate = []
        for seed in SEEDS:
            this_run = accuracy[(condition, fraction, seed)]
            gains_over_baseline.append(this_run - accuracy[("baseline", fraction, seed)])
            gains_over_duplicate.append(this_run - accuracy[("duplicate", fraction, seed)])
        baseline_row[f"{fraction}%"] = round(mean(gains_over_baseline), 2)
        duplicate_row[f"{fraction}%"] = round(mean(gains_over_duplicate), 2)
    gain_baseline_rows.append(baseline_row)
    gain_duplicate_rows.append(duplicate_row)

gain_baseline_df = pd.DataFrame(gain_baseline_rows)
gain_duplicate_df = pd.DataFrame(gain_duplicate_rows)


# ---------------------------------------------------------------------------
# 3. Pooled summary per fraction
# ---------------------------------------------------------------------------
# For each fraction, pool the paired differences of a group of TBA conditions
# (all 12, only Opus-MT, only Google). Each group at one fraction has
# (number of conditions x 3 seeds) pairs.

groups = {
    "all TBA": TBA_CONDITIONS,
    "Opus-MT": [condition for condition in TBA_CONDITIONS if condition.startswith("opus_")],
    "Google": [condition for condition in TBA_CONDITIONS if condition.startswith("google_")],
}

pooled_rows = []
for group_name, group_conditions in groups.items():
    for fraction in FRACTIONS:
        over_baseline = []
        over_duplicate = []
        for condition in group_conditions:
            for seed in SEEDS:
                this_run = accuracy[(condition, fraction, seed)]
                over_baseline.append(this_run - accuracy[("baseline", fraction, seed)])
                over_duplicate.append(this_run - accuracy[("duplicate", fraction, seed)])

        wins_over_duplicate = 0
        for difference in over_duplicate:
            if difference > 0:
                wins_over_duplicate = wins_over_duplicate + 1

        pooled_rows.append({
            "group": group_name,
            "fraction": f"{fraction}%",
            "pairs": len(over_duplicate),
            "mean_gain_vs_baseline": round(mean(over_baseline), 2),
            "mean_gain_vs_duplicate": round(mean(over_duplicate), 2),
            "share_beating_duplicate": round(wins_over_duplicate / len(over_duplicate), 2),
        })

pooled_df = pd.DataFrame(pooled_rows)


# ---------------------------------------------------------------------------
# 4. Save and print
# ---------------------------------------------------------------------------

tables = [
    ("accuracy_mean.csv", "Mean test accuracy (%)", accuracy_mean_df),
    ("accuracy_std.csv", "Spread of test accuracy over 3 seeds (std, points)", accuracy_std_df),
    ("macro_f1_mean.csv", "Mean test macro F1 (%)", macro_f1_df),
    ("gain_vs_baseline.csv", "Mean paired gain over the baseline (points)", gain_baseline_df),
    ("gain_vs_duplicate.csv", "Mean paired gain over the duplicate control (points)", gain_duplicate_df),
    ("pooled_summary.csv", "Pooled TBA gains per fraction", pooled_df),
]

for file_name, title, table in tables:
    table.to_csv(os.path.join(OUT_DIR, file_name), index=False)
    print()
    print(title)
    print(table.to_string(index=False))

print()
print(f"Saved {len(tables)} tables to {OUT_DIR}/")
