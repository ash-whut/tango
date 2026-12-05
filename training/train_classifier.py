# train_classifier.py
#
# Fine-tunes DeBERTa-v3-base as a sentiment classifier on one training
# condition, then evaluates it on the test set.
#
# One run = one condition + one data fraction + one seed.
#
# Conditions:
#   baseline         - the original sentences only
#   duplicate        - the original sentences plus an exact copy of each
#   <translator>_<pivot>, e.g. opus_de or google_fr
#                    - the original sentences plus their back-translated copies,
#                      read from data/augmented/<condition>.csv
#
# The model is downloaded from Hugging Face on the first run and cached after that.
#
# What gets saved (all under results/ unless --results-dir is given):
#   runs.csv                         one summary row per run (appended)
#   epoch_logs/<run_name>.csv        loss and validation scores for every epoch
#   predictions/<run_name>.csv       the prediction for every test sentence
#
# Usage:
#   python training/train_classifier.py --condition baseline --fraction 1 --seed 1
#   python training/train_classifier.py --condition opus_de --fraction 10 --seed 2
#
# Smoke test (one short run, saved separately from real results):
#   python training/train_classifier.py --condition baseline --fraction 1 --seed 1 --max-epochs 1 --results-dir results_smoke
#
# A run whose predictions file already exists is skipped, so a list of runs
# can be restarted after a crash.

import argparse
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Settings from the paper.
MODEL_NAME = "microsoft/deberta-v3-base"
LEARNING_RATE = 2e-5
BATCH_SIZE = 32
MAX_LENGTH = 64
ALL_FRACTIONS = [1, 5, 10, 50, 100]

TRAIN_FILE = "data/sst2_train_pool.csv"
VALIDATION_FILE = "data/sst2_validation.csv"
TEST_FILE = "data/sst2_test.csv"
AUGMENTED_DIR = "data/augmented"

parser = argparse.ArgumentParser()
parser.add_argument("--condition", required=True, help="baseline, duplicate, or <translator>_<pivot> such as opus_de")
parser.add_argument("--fraction", type=int, required=True, choices=ALL_FRACTIONS, help="percent of the training pool to use")
parser.add_argument("--seed", type=int, required=True, help="controls the subset drawn and the model initialization")
parser.add_argument("--max-epochs", type=int, default=10)
parser.add_argument("--patience", type=int, default=2, help="stop after this many epochs without a lower validation loss")
parser.add_argument("--results-dir", default="results")
args = parser.parse_args()

condition = args.condition
fraction = args.fraction
seed = args.seed
run_name = f"{condition}_p{fraction}_s{seed}"

runs_file = os.path.join(args.results_dir, "runs.csv")
epoch_log_dir = os.path.join(args.results_dir, "epoch_logs")
predictions_dir = os.path.join(args.results_dir, "predictions")
os.makedirs(epoch_log_dir, exist_ok=True)
os.makedirs(predictions_dir, exist_ok=True)

predictions_file = os.path.join(predictions_dir, f"{run_name}.csv")
if os.path.exists(predictions_file):
    print(f"{run_name}: already done ({predictions_file} exists), skipping")
    raise SystemExit

print(f"=== {run_name} ===")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Set every random seed, so the same run always gives the same result.
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------------------

pool_df = pd.read_csv(TRAIN_FILE)
validation_df = pd.read_csv(VALIDATION_FILE)
test_df = pd.read_csv(TEST_FILE)

validation_texts = validation_df["text"].tolist()
validation_labels = validation_df["label"].tolist()
test_texts = test_df["text"].tolist()
test_labels = test_df["label"].tolist()


# ---------------------------------------------------------------------------
# 2. Pick the training subset
# ---------------------------------------------------------------------------

def pick_subset_ids(fraction_percent):
    # Stratified, nested, without replacement:
    # for each class, shuffle that class's sentence IDs with the seed, then
    # take the first round(fraction x class size). Every fraction shuffles the
    # same way, so a smaller subset is always inside a bigger one.
    rng = random.Random(seed)
    chosen_ids = []
    for label in [0, 1]:
        class_ids = pool_df[pool_df["label"] == label]["sentence_id"].tolist()
        class_ids.sort()
        rng.shuffle(class_ids)
        count = round(len(class_ids) * fraction_percent / 100)
        chosen_ids.extend(class_ids[:count])
    return sorted(chosen_ids)


# Safety check: every subset must contain the smaller ones.
previous_ids = set()
for check_fraction in ALL_FRACTIONS:
    check_ids = set(pick_subset_ids(check_fraction))
    assert previous_ids.issubset(check_ids), "subsets are not nested"
    previous_ids = check_ids

subset_ids = pick_subset_ids(fraction)
subset_df = pool_df[pool_df["sentence_id"].isin(subset_ids)]


# ---------------------------------------------------------------------------
# 3. Build the training set for this condition
# ---------------------------------------------------------------------------

train_texts = subset_df["text"].tolist()
train_labels = subset_df["label"].tolist()
original_count = len(train_texts)
copies_added = 0
copies_dropped = 0

if condition == "baseline":
    translator = "none"
    pivot = "none"

elif condition == "duplicate":
    translator = "none"
    pivot = "none"
    train_texts = train_texts + subset_df["text"].tolist()
    train_labels = train_labels + subset_df["label"].tolist()
    copies_added = original_count

else:
    # Augmented condition, e.g. "opus_de" -> translator "opus", pivot "de".
    parts = condition.split("_")
    translator = parts[0]
    pivot = parts[1]
    augmented_file = os.path.join(AUGMENTED_DIR, f"{condition}.csv")
    augmented_df = pd.read_csv(augmented_file, keep_default_na=False)
    augmented_df = augmented_df[augmented_df["sentence_id"].isin(subset_ids)]

    # Each copy keeps the label of the sentence it came from.
    # Empty copies (failed translations) are skipped and counted.
    for index, row in augmented_df.iterrows():
        copy_text = str(row["augmented"]).strip()
        if copy_text == "":
            copies_dropped = copies_dropped + 1
            continue
        train_texts.append(copy_text)
        train_labels.append(int(row["label"]))
        copies_added = copies_added + 1

print(f"Training sentences: {len(train_texts)} ({original_count} original + {copies_added} copies, {copies_dropped} empty copies skipped)")


# ---------------------------------------------------------------------------
# 4. Load the model and tokenizer
# ---------------------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
# Keep the weights in full precision; mixed precision is applied during training.
model = model.float().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

# How many training sentences are longer than MAX_LENGTH tokens (and get cut).
too_long_count = 0
for text in train_texts:
    if len(tokenizer(text)["input_ids"]) > MAX_LENGTH:
        too_long_count = too_long_count + 1
truncated_share = too_long_count / len(train_texts)
print(f"Training sentences longer than {MAX_LENGTH} tokens: {too_long_count} ({truncated_share:.1%})")


# ---------------------------------------------------------------------------
# 5. Helper functions: prediction and scores
# ---------------------------------------------------------------------------

def predict(texts, labels):
    # Run the model over texts. Returns predicted labels, the probability of
    # "positive" for each text, and the average loss.
    model.eval()
    all_probabilities = []
    loss_total = 0.0
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]
        batch_labels = torch.tensor(labels[start:start + BATCH_SIZE]).to(device)
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                output = model(**encoded, labels=batch_labels)
        loss_total = loss_total + output.loss.item() * len(batch_texts)
        probabilities = torch.softmax(output.logits.float(), dim=-1)[:, 1]
        all_probabilities.extend(probabilities.cpu().tolist())

    predicted_labels = []
    for probability in all_probabilities:
        if probability >= 0.5:
            predicted_labels.append(1)
        else:
            predicted_labels.append(0)
    average_loss = loss_total / len(texts)
    return predicted_labels, all_probabilities, average_loss


def compute_scores(true_labels, predicted_labels):
    # Accuracy, F1 for each class, and macro F1 (the average of the two).
    correct = 0
    for true, predicted in zip(true_labels, predicted_labels):
        if true == predicted:
            correct = correct + 1
    accuracy = correct / len(true_labels)

    f1_per_class = {}
    for label in [0, 1]:
        true_positive = 0
        false_positive = 0
        false_negative = 0
        for true, predicted in zip(true_labels, predicted_labels):
            if predicted == label and true == label:
                true_positive = true_positive + 1
            elif predicted == label and true != label:
                false_positive = false_positive + 1
            elif predicted != label and true == label:
                false_negative = false_negative + 1
        if true_positive == 0:
            f1_per_class[label] = 0.0
        else:
            precision = true_positive / (true_positive + false_positive)
            recall = true_positive / (true_positive + false_negative)
            f1_per_class[label] = 2 * precision * recall / (precision + recall)

    macro_f1 = (f1_per_class[0] + f1_per_class[1]) / 2
    return accuracy, f1_per_class[0], f1_per_class[1], macro_f1


# ---------------------------------------------------------------------------
# 6. Training loop with early stopping
# ---------------------------------------------------------------------------

shuffle_rng = random.Random(seed)
order = list(range(len(train_texts)))

best_validation_loss = float("inf")
best_validation_accuracy = 0.0   # accuracy at the best-loss epoch, for the record
best_epoch = 0
best_state = None
epochs_without_improvement = 0
stopped_early = False
total_updates = 0
epoch_rows = []

training_start = time.time()

for epoch in range(1, args.max_epochs + 1):
    epoch_start = time.time()
    model.train()
    shuffle_rng.shuffle(order)

    loss_total = 0.0
    sentences_seen = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch_indices = order[start:start + BATCH_SIZE]
        batch_texts = []
        batch_label_list = []
        for i in batch_indices:
            batch_texts.append(train_texts[i])
            batch_label_list.append(train_labels[i])
        batch_labels = torch.tensor(batch_label_list).to(device)
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            output = model(**encoded, labels=batch_labels)
        scaler.scale(output.loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_updates = total_updates + 1
        loss_total = loss_total + output.loss.item() * len(batch_indices)
        sentences_seen = sentences_seen + len(batch_indices)

    train_loss = loss_total / sentences_seen

    # Score on the validation set.
    validation_predictions, validation_probabilities, validation_loss = predict(validation_texts, validation_labels)
    val_accuracy, val_f1_negative, val_f1_positive, val_macro_f1 = compute_scores(validation_labels, validation_predictions)

    # Keep the model from the epoch with the lowest validation loss.
    # Loss is used instead of accuracy because it changes smoothly: with very
    # little data (1% = 3 updates per epoch) accuracy jumps around and stopped
    # training after only 15 updates while the loss was still falling.
    improved = validation_loss < best_validation_loss
    if improved:
        best_validation_loss = validation_loss
        best_validation_accuracy = val_accuracy
        best_epoch = epoch
        epochs_without_improvement = 0
        best_state = {}
        for name, tensor in model.state_dict().items():
            best_state[name] = tensor.detach().cpu().clone()
    else:
        epochs_without_improvement = epochs_without_improvement + 1

    epoch_seconds = time.time() - epoch_start
    epoch_rows.append({
        "epoch": epoch,
        "train_loss": round(train_loss, 5),
        "validation_loss": round(validation_loss, 5),
        "validation_accuracy": round(val_accuracy, 5),
        "validation_macro_f1": round(val_macro_f1, 5),
        "updates_so_far": total_updates,
        "seconds": round(epoch_seconds, 1),
        "improved": improved,
    })
    print(f"epoch {epoch}: train loss {train_loss:.4f}, validation loss {validation_loss:.4f}, "
          f"validation accuracy {val_accuracy:.4f}, macro F1 {val_macro_f1:.4f} ({epoch_seconds:.0f} s)")

    if epochs_without_improvement >= args.patience:
        stopped_early = True
        print(f"Stopping early: no improvement for {args.patience} epochs")
        break

training_seconds = time.time() - training_start
epochs_run = len(epoch_rows)


# ---------------------------------------------------------------------------
# 7. Test the best model
# ---------------------------------------------------------------------------

model.load_state_dict(best_state)
test_predictions, test_probabilities, test_loss = predict(test_texts, test_labels)
test_accuracy, test_f1_negative, test_f1_positive, test_macro_f1 = compute_scores(test_labels, test_predictions)

# Share of test sentences predicted positive. Near 0% or 100% means the
# model collapsed to always predicting one class.
share_predicted_positive = sum(test_predictions) / len(test_predictions)

print(f"Best epoch: {best_epoch} of {epochs_run}")
print(f"Test accuracy {test_accuracy:.4f}, macro F1 {test_macro_f1:.4f} "
      f"(negative F1 {test_f1_negative:.4f}, positive F1 {test_f1_positive:.4f}), "
      f"predicted positive {share_predicted_positive:.1%}")


# ---------------------------------------------------------------------------
# 8. Save everything
# ---------------------------------------------------------------------------

# Epoch log.
epoch_log_file = os.path.join(epoch_log_dir, f"{run_name}.csv")
pd.DataFrame(epoch_rows).to_csv(epoch_log_file, index=False)

# Every test prediction (needed later for confidence intervals and flip analysis).
predictions_df = pd.DataFrame({
    "sentence_id": test_df["sentence_id"],
    "label": test_labels,
    "predicted": test_predictions,
    "probability_positive": test_probabilities,
})
predictions_df.to_csv(predictions_file, index=False)

# One summary row for this run.
summary_row = pd.DataFrame([{
    "run_name": run_name,
    "condition": condition,
    "translator": translator,
    "pivot": pivot,
    "fraction": fraction,
    "seed": seed,
    "original_sentences": original_count,
    "copies_added": copies_added,
    "copies_dropped": copies_dropped,
    "train_sentences": len(train_texts),
    "truncated_share": round(truncated_share, 5),
    "epochs_run": epochs_run,
    "best_epoch": best_epoch,
    "stopped_early": stopped_early,
    "total_updates": total_updates,
    "training_seconds": round(training_seconds, 1),
    "early_stopping_metric": "validation_loss",
    "best_validation_loss": round(best_validation_loss, 5),
    "best_validation_accuracy": round(best_validation_accuracy, 5),
    "test_loss": round(test_loss, 5),
    "test_accuracy": round(test_accuracy, 5),
    "test_macro_f1": round(test_macro_f1, 5),
    "test_f1_negative": round(test_f1_negative, 5),
    "test_f1_positive": round(test_f1_positive, 5),
    "test_share_predicted_positive": round(share_predicted_positive, 5),
    "model": MODEL_NAME,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "max_epochs": args.max_epochs,
    "patience": args.patience,
    "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}])
write_header = not os.path.exists(runs_file)
summary_row.to_csv(runs_file, mode="a", header=write_header, index=False)

print(f"Saved: {runs_file}, {epoch_log_file}, {predictions_file}")
