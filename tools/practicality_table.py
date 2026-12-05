# practicality_table.py
#
# Puts the cost of each TBA condition next to what it gained in Experiment 1.
# Reads only saved files; trains nothing and needs no GPU.
# Run tools/accuracy_tables.py first (it makes the gain tables read here).
#
# One row per TBA condition, plus the duplicate control (the free alternative):
#   translation_minutes      wall-clock time to back-translate all 6,920 sentences
#   own_junk_share           share of this translator's TBA versions that were junk
#   removed_share            share removed in the end (junk + paired removal)
#   judge_minutes            time for the Llama judge to score this condition
#   training_seconds_100     mean training time per run at 100%
#   training_vs_baseline_100 that time divided by the baseline's
#   gain_vs_baseline_<f>     mean paired accuracy gain over the baseline (points)
#   gain_vs_duplicate_<f>    mean paired accuracy gain over the duplicate control
#
# Writes results/tables/practicality.csv and prints it, plus totals per translator.
#
# Usage:
#   python tools/practicality_table.py

import os

import pandas as pd

OPUS_TIMING_FILE = "data/augmented/timing_opus.csv"
GOOGLE_TIMING_FILE = "data/augmented/timing_google.csv"
REMOVED_FILE = "data/augmented/removed_rows.csv"
JUDGE_TIMING_FILE = "data/judge/timing_judge.csv"
RUNS_FILE = "results/runs.csv"
GAIN_BASELINE_FILE = "results/tables/gain_vs_baseline.csv"
GAIN_DUPLICATE_FILE = "results/tables/gain_vs_duplicate.csv"
OUT_FILE = "results/tables/practicality.csv"

POOL_SIZE = 6920
FRACTIONS_SHOWN = [1, 5, 100]

PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
TRANSLATORS = ["opus", "google"]

# ---------------------------------------------------------------------------
# Load everything
# ---------------------------------------------------------------------------

opus_timing = pd.read_csv(OPUS_TIMING_FILE)
google_timing = pd.read_csv(GOOGLE_TIMING_FILE)
removed_df = pd.read_csv(REMOVED_FILE, keep_default_na=False)
runs_df = pd.read_csv(RUNS_FILE)
gain_baseline_df = pd.read_csv(GAIN_BASELINE_FILE).set_index("condition")
gain_duplicate_df = pd.read_csv(GAIN_DUPLICATE_FILE).set_index("condition")

# Judge timing: the file also has the 320-pair timing test, so for each
# condition keep the row with the most pairs (the full run).
judge_minutes = {}
if os.path.exists(JUDGE_TIMING_FILE):
    judge_timing = pd.read_csv(JUDGE_TIMING_FILE)
    best_pairs = {}
    for index, row in judge_timing.iterrows():
        name = row["name"]
        if name not in best_pairs or row["pairs"] > best_pairs[name]:
            best_pairs[name] = row["pairs"]
            judge_minutes[name] = round(row["seconds_this_session"] / 60, 1)

# Mean training time per run at 100%.
training_seconds_100 = {}
runs_100 = runs_df[runs_df["fraction"] == 100]
for condition in runs_100["condition"].unique():
    times = runs_100[runs_100["condition"] == condition]["training_seconds"].tolist()
    training_seconds_100[condition] = sum(times) / len(times)
baseline_seconds_100 = training_seconds_100["baseline"]


# ---------------------------------------------------------------------------
# Build one row per condition
# ---------------------------------------------------------------------------

rows = []
for translator in TRANSLATORS:
    for pivot in PIVOTS:
        condition = f"{translator}_{pivot}"
        row = {"condition": condition, "translator": translator, "pivot": pivot}

        # Translation time.
        if translator == "opus":
            seconds = opus_timing[opus_timing["pivot"] == pivot]["seconds"].sum()
        else:
            seconds = google_timing[google_timing["pivot"] == pivot]["seconds_this_session"].sum()
        row["translation_minutes"] = round(seconds / 60, 1)

        # Junk: this translator's own junk, and everything removed in the end.
        this_condition = removed_df[(removed_df["translator"] == translator) & (removed_df["pivot"] == pivot)]
        own_junk = 0
        for reason in this_condition["reason"]:
            if not reason.startswith("paired"):
                own_junk = own_junk + 1
        row["own_junk_share"] = round(own_junk / POOL_SIZE, 4)
        row["removed_share"] = round(len(this_condition) / POOL_SIZE, 4)

        row["judge_minutes"] = judge_minutes.get(condition)
        row["training_seconds_100"] = round(training_seconds_100[condition], 1)
        row["training_vs_baseline_100"] = round(training_seconds_100[condition] / baseline_seconds_100, 2)

        for fraction in FRACTIONS_SHOWN:
            row[f"gain_vs_baseline_{fraction}"] = gain_baseline_df.loc[condition, f"{fraction}%"]
            row[f"gain_vs_duplicate_{fraction}"] = gain_duplicate_df.loc[condition, f"{fraction}%"]
        rows.append(row)

# The duplicate control: no translation, no junk, no judge.
duplicate_row = {
    "condition": "duplicate",
    "translator": "none",
    "pivot": "none",
    "translation_minutes": 0.0,
    "own_junk_share": 0.0,
    "removed_share": 0.0,
    "judge_minutes": None,
    "training_seconds_100": round(training_seconds_100["duplicate"], 1),
    "training_vs_baseline_100": round(training_seconds_100["duplicate"] / baseline_seconds_100, 2),
}
for fraction in FRACTIONS_SHOWN:
    duplicate_row[f"gain_vs_baseline_{fraction}"] = gain_baseline_df.loc["duplicate", f"{fraction}%"]
    duplicate_row[f"gain_vs_duplicate_{fraction}"] = 0.0
rows.append(duplicate_row)

table = pd.DataFrame(rows)
table.to_csv(OUT_FILE, index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("Practicality table")
print(table.to_string(index=False))

# ---------------------------------------------------------------------------
# Totals per translator (all six pivots)
# ---------------------------------------------------------------------------

print()
print("Totals over all six pivots:")
for translator in TRANSLATORS:
    translator_rows = table[table["translator"] == translator]
    total_minutes = translator_rows["translation_minutes"].sum()
    print(f"  {translator}: translation {total_minutes:.0f} min ({total_minutes / 60:.1f} h)")
print(f"  duplicate: translation 0 min")
print()
print("Saved", OUT_FILE)
