#!/bin/bash
# run_baseline_grid.sh
#
# Trains the baseline condition for every data fraction and seed (15 runs).
# Runs that already finished are skipped by training/train_classifier.py, so this can
# be restarted after a crash.
#
# Usage (from the repo root, not from scripts/, in the tango-tba environment):
#   bash scripts/run_baseline_grid.sh

for seed in 1 2 3; do
  for fraction in 1 5 10 50 100; do
    python training/train_classifier.py --condition baseline --fraction $fraction --seed $seed
  done
done
