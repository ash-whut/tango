# Let's TANGO: Is Translation Based Augmentation Practical?

Translation-based augmentation (TBA) makes extra training data by back-translating each sentence: English → a pivot language → English. The round trip usually rewords the sentence while keeping its meaning, so the classifier sees new versions of the same examples. TANGO proposed an LLM judge that scores how good each back-translation is. This project contains tools to verify the performance of TBA in a data scarce environment on a downstream training task and also checks whether the Llama judge agrees with human sentiment labeling.

## What's in this directory

Every script is run from the repo root, e.g. `python tools/auroc.py`.

- `presentation.pdf` - Presentation slides
- `report.pdf` - Project report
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
- **A Hugging Face account with access to `meta-llama/Llama-3.2-1B`**, which is gated. Needed for scoring the models using this LLM judge. See [Hugging Face access](#hugging-face-access) below.

### Get the project

Use **one** of the two options below. Both end with you inside the project folder, `tango/`.

#### Option A: from the ZIP file

1. Unzip the file (or extract it with your file manager):

   ```bash
   unzip tango_submission.zip
   ```

2. Move into the project folder:

   ```bash
   cd tango
   ```

#### Option B: from GitHub

1. Clone the repo:

   ```bash
   git clone https://github.com/ash-whut/tango.git
   ```

2. Move into it:

   ```bash
   cd tango
   ```

### Install

Run these from inside the `tango/` folder, whichever option you used above.

1. Create and activate a conda environment (Python 3.11):

   ```bash
   conda create -n tango-tba python=3.11
   conda activate tango-tba
   ```

2. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```
   
### Dataset

Run these in order from the repo root. Everything is written to `data/`.

1. Download SST-2 and write the train, validation and test splits:

   ```bash
   python dataset/build_dataset.py
   ```

2. Back-translate the training set with Opus-MT (all 6 pivots):

   ```bash
   python dataset/translate_opus.py
   ```

3. Back-translate the training set with Google Translate (all 6 pivots). This took about 25 hours for us. Progress is saved, so if it stops, run it again and it continues where it left off.

   ```bash
   python dataset/translate_google.py
   ```

4. Remove junk back-translations. This needs both translators' files, because a sentence removed for one translator is removed for the other too. Add `--dry-run` first to only see the counts.

   ```bash
   python dataset/remove_junk_copies.py
   ```

To test the translation scripts quickly before the full runs:

```bash
# First 50 sentences only, all 6 pivots (written to separate *_limit50.csv files)
python dataset/translate_opus.py --limit 50
python dataset/translate_google.py --limit 50

# Only some pivots, e.g. German and French
python dataset/translate_opus.py --pivots de fr
python dataset/translate_google.py --pivots de fr

# Both: first 50 sentences, German only
python dataset/translate_opus.py --limit 50 --pivots de
python dataset/translate_google.py --limit 50 --pivots de
```

### Hugging Face access

The Llama judge (`meta-llama/Llama-3.2-1B`) is a gated model: Meta has to approve your request before you can download it. You need this for scoring the augmented samples using `scoring/judge_score.py`.

1. Open the model page: https://huggingface.co/meta-llama/Llama-3.2-1B. While you are logged out, the page shows a box saying *"You need to agree to share your Hugging Face information to access this model"*, with **Log in** and **Sign Up** buttons at the bottom.
2. Click **Log in** (or **Sign Up** to create a free account first).
3. Back on the model page, the same box now shows the Llama 3.2 Community License Agreement with a short form. Fill it in, accept the license and submit.
4. Wait for approval. You can check the status under your Hugging Face **Settings → Gated Repositories**. Once approved, the box disappears and the model card shows normally.
5. Create an access token: **Settings → Access Tokens → Create new token**, token type **Read**. Copy the token.
6. Log in from the terminal (inside the `tango-tba` environment) and paste the token when asked:

   ```bash
   hf auth login
   ```

   The token is saved on your machine, so you only do this once. The judge script then downloads the model automatically on its first run.

## Hardware

All experiments ran on a GPU enabled server. Every runtime in this project refers to a machine running with the following hardware

- **GPU:** NVIDIA GeForce RTX 4070
- **CPU:** Intel Core i7-13700K
- **RAM:** 32 GB DDR5
- **OS:** Ubuntu 26.04

## Experiment 1: does TBA help on sparse data?

DeBERTa-v3-base is fine-tuned on 14 conditions × 5 training fractions (1, 5, 10, 50, 100%) × 3 seeds (1, 2, 3) = 210 runs:

- `baseline`: the original sentences only
- `duplicate`: the originals plus an exact copy of each (same amount of data as TBA, no new wording)
- `opus_<pivot>` and `google_<pivot>`: the originals plus their back-translations, for the 6 pivots `de`, `fr`, `zh`, `hu`, `ar`, `ml`

Each run trains for up to 10 epochs with early stopping on validation loss (patience 2), keeps the best epoch's weights, and is tested on the SST-2 test set. Run the dataset steps above first.

### 1. Train

Run the four grids. All 210 runs took about 2.5 hours on the RTX 4070 (see [Hardware](#hardware)).

```bash
bash scripts/run_baseline_grid.sh     # 15 runs
bash scripts/run_duplicate_grid.sh    # 15 runs
bash scripts/run_opus_grid.sh         # 90 runs
bash scripts/run_google_grid.sh       # 90 runs
```

A run whose predictions file already exists is skipped, so if a grid stops, run the same command again and it continues.

To run a single condition, fraction and seed:

```bash
python training/train_classifier.py --condition opus_de --fraction 10 --seed 2
```

To check that training works before the full grid (one short run, saved to `results_smoke/` instead of `results/`):

```bash
python training/train_classifier.py --condition baseline --fraction 1 --seed 1 --max-epochs 1 --results-dir results_smoke
```

Training writes to `results/`:

- `runs.csv`: one summary row per run (test accuracy, macro-F1, best epoch, training time)
- `epoch_logs/<run>.csv`: loss and validation scores for every epoch
- `predictions/<run>.csv`: the prediction for every test sentence

### 2. Tables and figures

Run `accuracy_tables.py` first; `practicality_table.py` reads its gain tables.

```bash
python tools/accuracy_tables.py       # results/tables/: accuracy_mean, accuracy_std, macro_f1_mean,
                                      #   gain_vs_baseline, gain_vs_duplicate, pooled_summary
python tools/accuracy_figures.py      # results/figures/: learning_curve, tba_vs_duplicate
python tools/epoch_curves.py          # results/figures/: epoch_curves (all seeds) and epoch_curves_seed1/2/3
python tools/practicality_table.py    # results/tables/practicality.csv
```

Each TBA run is compared with the baseline or duplicate run that has the same fraction and seed, then averaged over the 3 seeds. The `judge_minutes` column in `practicality.csv` is left empty until Experiment 2 has been run.

## Experiment 2: does TANGO's judge spot bad back-translations?

Every back-translation in the 12 TBA conditions (about 81,700 pairs) is scored by TANGO's Llama-3.2-1B judge (semantic, error and diversity, 0–100) and by four reference metrics (BLEU, METEOR, ROUGE-1 F1 and all-MiniLM-L6-v2 embedding similarity). 500 changed back-translations, picked at random, are then hand-labeled for sentiment. A back-translation is bad if its hand label is the opposite of the original's dataset label (a flip) or unclear. Each score is graded by its AUROC for telling bad back-translations from good ones, with the hand labels as ground truth.

Run the dataset steps and the [Hugging Face access](#hugging-face-access) steps first. Experiment 2 does not need any classifiers trained, with one exception: `tools/condition_level.py` compares each condition's scores with its accuracy gain from Experiment 1, so run Experiment 1 (training and `tools/accuracy_tables.py`) before that one script.

### 1. Score

```bash
python scoring/judge_score.py                 # Llama judge, all 12 conditions -> data/judge/judge_<condition>.csv
python scoring/judge_score.py --removed       # judge on the removed junk rows -> data/judge/judge_removed.csv
python scoring/compute_metrics.py             # metrics, all 12 conditions -> data/metrics/metrics_<condition>.csv
python scoring/compute_metrics.py --removed   # metrics on the removed junk rows -> data/metrics/metrics_removed.csv
```

The judge took about 3 minutes per condition on the RTX 4070 (about 35 minutes for all 12). Its times and the number of unreadable replies per condition are logged in `data/judge/timing_judge.csv`. If the judge stops, run it again and it continues where it left off. `compute_metrics.py` skips conditions whose output file already exists, so rerunning it redoes only the unfinished ones.

To time the judge before the full run (first 320 pairs of one condition, saved to a separate `_limit320` file):

```bash
python scoring/judge_score.py --limit 320 --conditions opus_de
```

To score only some conditions:

```bash
python scoring/judge_score.py --conditions opus_ar google_ar
python scoring/compute_metrics.py --conditions opus_de
```

### 2. Hand-label

1. Draw the 500 back-translations to label. The draw uses a fixed seed, so it always picks the same 500.

   ```bash
   python labeling/make_labeling_sheet.py
   ```

   This writes `data/labels/to_label.csv` (what you label: the back-translation only) and `data/labels/key.csv` (which condition and original sentence each item came from). Don't open `key.csv` until labeling is done. The script refuses to run if `to_label.csv` already exists, so it can't overwrite your labels.

2. Label them in the terminal:

   ```bash
   python labeling/label_items.py
   ```

   It shows one back-translation at a time, with nothing else. Judge its sentiment as if you had never seen the original:

   - `p` positive, `n` negative, `u` unclear (can't tell, nonsense or neutral)
   - `b` go back one item, `q` save and quit

   Every answer is saved right away. Run the command again to continue from the first unlabeled item.

### 3. Tables and figures

These read only saved files, so they need no GPU. Run `join_labels.py` first; the other scripts read the table it writes.

```bash
python tools/join_labels.py         # data/labels/labeled_scores.csv: hand labels + every score, one row per item
python tools/auroc.py               # results/tables/auroc.csv, results/figures/auroc: the main result
python tools/flip_rates.py          # results/tables/flip_rates.csv
python tools/sentiment_bias.py      # results/tables/: judge_sentiment_bias, auroc_within_sentiment
python tools/removed_vs_kept.py     # results/tables/removed_vs_kept.csv
python tools/judge_unparsed.py      # results/tables/judge_unparsed.csv
python tools/condition_level.py     # results/tables/: condition_level_1pct, condition_level_1pct_spearman;
                                    #   results/figures/condition_level_1pct (needs Experiment 1's tables)
```

- `auroc.py`: AUROC of each score with a 95% bootstrap range (2,000 resamples), for two comparisons: flips vs. kept, and flips + unclear vs. kept. The judge's error score is negated so that higher always means a better translation.
- `flip_rates.py`: how many of the 500 were kept, flipped or unclear, overall, per translator and per condition.
- `sentiment_bias.py`: the judge's mean scores for positive vs. negative sentences, and the AUROC repeated within each sentiment.
- `removed_vs_kept.py`: whether each score rates the removed junk back-translations lower than the kept ones. No hand labels needed.
- `judge_unparsed.py`: how often the judge's reply had no readable scores. Those pairs are left out of every analysis.
- `condition_level.py`: per condition, the mean of each score against TBA's gain over duplicate at 1% (Experiment 1).

## Credit

This project builds on the original TANGO repository: https://github.com/mabonmn/TANGO. `scoring/judge_score.py` is a rewrite of its `berteval.py` (same model and prompt), and the reference metrics in `scoring/compute_metrics.py` follow its `ResultViz.ipynb`.
