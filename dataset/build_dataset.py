# build_dataset.py
#
# Downloads the sentence-level SST-2 dataset (SetFit/sst2) from Hugging Face
# and writes three CSV files to data/:
#   sst2_train_pool.csv  - the training set (the pool we subsample from)
#   sst2_validation.csv  - the validation set (used for early stopping)
#   sst2_test.csv        - the test set (used for final reporting)
#
# Each file has the columns: sentence_id, text, label
# Label 0 = negative, label 1 = positive.
#
# Usage (from the repo root, so data/ is found):
#   python dataset/build_dataset.py

import os

from datasets import load_dataset

OUT_DIR = "data"

os.makedirs(OUT_DIR, exist_ok=True)

# Download SST-2. The first run downloads it, later runs use the local cache.
ds = load_dataset("SetFit/sst2")

# Turn the Hugging Face splits into pandas tables.
train_df = ds["train"].to_pandas()
validation_df = ds["validation"].to_pandas()
test_df = ds["test"].to_pandas()

# Give every sentence an ID. The ID is its row number inside its own file.
train_df.insert(0, "sentence_id", range(len(train_df)))
validation_df.insert(0, "sentence_id", range(len(validation_df)))
test_df.insert(0, "sentence_id", range(len(test_df)))

# Keep only the columns we use.
train_df = train_df[["sentence_id", "text", "label"]]
validation_df = validation_df[["sentence_id", "text", "label"]]
test_df = test_df[["sentence_id", "text", "label"]]

# Save the three files.
train_df.to_csv(os.path.join(OUT_DIR, "sst2_train_pool.csv"), index=False)
validation_df.to_csv(os.path.join(OUT_DIR, "sst2_validation.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "sst2_test.csv"), index=False)

# Print a short summary so we can check the sizes and class balance.
print("Training pool:", len(train_df), "sentences")
print("Validation:  ", len(validation_df), "sentences")
print("Test:        ", len(test_df), "sentences")
print()
print("Training pool label counts (0 = negative, 1 = positive):")
print(train_df["label"].value_counts().sort_index())
