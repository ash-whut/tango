# Let's TANGO: Is Translation Based Augmentation Practical?

Translation-based augmentation (TBA) makes extra training data by back-translating each sentence: English → a pivot language → English. The round trip usually rewords the sentence while keeping its meaning, so the classifier sees new versions of the same examples. TANGO proposed an LLM judge that scores how good each back-translation is. This project contains tools to verify the performance of TBA in a data scarce environment on a downstream training task and also checks whether the Llama judge agrees with human sentiment labeling.

## What's in this directory

Every script is run from the repo root, e.g. `python tools/auroc.py`.

- `lets_tango.pptx` - Presentation slides
- `requirements.txt` - Python packages
- `dataset/` - Builds the training data
- `training/` - Trains the classifier
- `scripts/` - Shell scripts that run the full training grid
- `scoring/` - Scores every back-translation (judge and metrics)
- `labeling/` - Hand-labeling of back-translations
- `tools/` - Analysis: tables and figures
- `data/` - Generated: SST-2 splits, back-translations, judge and metric scores, hand labels
- `results/` - Generated: run results, per-epoch logs, predictions, tables and figures

### Scripts

- `dataset/build_dataset.py` - Downloads sentence-level SST-2 (`SetFit/sst2`) and writes the train, validation and test splits to `data/`
- `dataset/translate_opus.py` - Back-translates the training set with Opus-MT, one file per pivot language
- `dataset/translate_google.py` - Back-translates the training set with Google Translate (`googletrans`), one file per pivot language
- `dataset/remove_junk_copies.py` - Removes junk back-translations (no letters, or over 2.5× the original's length) and logs them
- `training/train_classifier.py` - Fine-tunes DeBERTa-v3-base for one condition, data fraction and seed
- `scripts/run_baseline_grid.sh` - All baseline runs (5 fractions × 3 seeds)
- `scripts/run_duplicate_grid.sh` - All duplicate-control runs
- `scripts/run_opus_grid.sh` - All Opus-MT TBA runs (6 pivots × 5 fractions × 3 seeds)
- `scripts/run_google_grid.sh` - All Google TBA runs
- `scoring/judge_score.py` - Scores every back-translation with TANGO's Llama-3.2-1B judge (semantic, error, diversity)
- `scoring/compute_metrics.py` - BLEU, METEOR, ROUGE-1 F1 and embedding similarity for every back-translation
- `labeling/make_labeling_sheet.py` - Picks 500 random changed back-translations to hand-label
- `labeling/label_items.py` - Hand-label them in the terminal (positive, negative, unclear)
- `tools/accuracy_tables.py` - Experiment 1 tables: mean accuracy, macro-F1, gains over baseline and duplicate
- `tools/accuracy_figures.py` - Experiment 1 figures: learning curve, TBA vs. duplicate
- `tools/epoch_curves.py` - Validation loss and accuracy per epoch for every training run
- `tools/practicality_table.py` - Cost of each TBA condition (time, junk) next to its accuracy gain
- `tools/join_labels.py` - Joins the hand labels with every score into one table; run before the other Experiment 2 tools
- `tools/auroc.py` - Main Experiment 2 result: AUROC of each score for telling bad back-translations from good ones
- `tools/flip_rates.py` - How often back-translations flip the sentiment, by translator and condition
- `tools/sentiment_bias.py` - The judge's sentiment bias, and AUROC within each sentiment
- `tools/removed_vs_kept.py` - Whether the scores notice the junk back-translations that were removed
- `tools/condition_level.py` - Per condition: mean scores vs. TBA's gain over duplicate at 1%
- `tools/judge_unparsed.py` - How often the judge's reply could not be read



## Setup

### Prerequisites

- **Anaconda**. Follow the official install guide for your operating system: https://www.anaconda.com/docs/getting-started/installation
- **A Hugging Face account with access to `meta-llama/Llama-3.2-1B`**, which is gated. Only needed for `scoring/judge_score.py`. Request access on the model page (https://huggingface.co/meta-llama/Llama-3.2-1B), then log in once with `hf auth login` after installing the requirements.

### Install

1. Clone the repo:

   ```sh
   git clone git@github.com:ash-whut/tango.git
   ```

2. Move into it:

   ```sh
   cd tango-tba-experiments
   ```

3. Create and activate a conda environment (Python 3.11):

   ```sh
   conda create -n tango-tba python=3.11
   conda activate tango-tba
   ```

4. Install the requirements:

   ```sh
   pip install -r requirements.txt
   ```

## Credit

This project builds on the original TANGO repository: https://github.com/mabonmn/TANGO. `scoring/judge_score.py` is a rewrite of its `berteval.py` (same model and prompt), and the reference metrics in `scoring/compute_metrics.py` follow its `ResultViz.ipynb`.
