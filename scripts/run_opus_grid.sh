#!/bin/bash
# run_opus_grid.sh
#
# Trains every Opus-MT condition for every data fraction and seed
# (6 pivots x 5 fractions x 3 seeds = 90 runs).
# Each run trains on the originals plus their Opus-MT back-translations,
# read from data/augmented/opus_<pivot>.csv.
# Runs that already finished are skipped by training/train_classifier.py, so this can
# be restarted after a crash.
#
# Usage (from the repo root, not from scripts/, in the tango-tba environment):
#   bash scripts/run_opus_grid.sh

for pivot in de fr zh hu ar ml; do
  for seed in 1 2 3; do
    for fraction in 1 5 10 50 100; do
      python training/train_classifier.py --condition opus_$pivot --fraction $fraction --seed $seed
    done
  done
done
