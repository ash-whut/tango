# remove_junk_copies.py
#
# Removes junk back-translated copies from data/augmented/ and logs them.
#
# A copy is junk if either is true:
#   1. It has no letters at all, e.g. ".", "...", "-- -- --", ". . . . ."
#      (Google returned "." for some Malayalam sentences; Opus-MT sometimes
#      outputs only punctuation.)
#   2. It has more than 2.5 times as many words as the original sentence.
#      These are translations that got stuck repeating themselves or made
#      up unrelated text, e.g.
#        "compellingly watchable ."  ->  "It is not the Qur 'an , the Qur 'an , ..."
#        "fluffy and disposible ."   ->  "As a result, we were able to get to know each other better."
#
# Rows are removed in pairs: if a sentence's copy is junk for one translator,
# the same sentence is removed from the other translator's file for that
# pivot too. That way opus_<pivot> and google_<pivot> always contain the same
# source sentences, so the two translators are compared on equal footing.
#
# Only copies are removed. The original sentences stay in the training pool
# (data/sst2_train_pool.csv), so every run still trains on all its originals;
# a removed sentence just gets no copy.
#
# Outputs:
#   data/augmented/<translator>_<pivot>.csv      rewritten without the removed rows
#   data/augmented/<translator>_<pivot>.before_filter.csv
#                                                untouched copy made the first time
#   data/augmented/removed_rows.csv              every removed row, with the reason
#
# The script always starts from the .before_filter.csv copies when they exist,
# so running it twice gives the same result and the log is never lost.
#
# Usage:
#   python dataset/remove_junk_copies.py --dry-run   # only print counts, change nothing
#   python dataset/remove_junk_copies.py             # remove and log

import argparse
import os
import shutil

import pandas as pd

ALL_PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
TRANSLATORS = ["opus", "google"]
AUGMENTED_DIR = "data/augmented"
REMOVED_FILE = "data/augmented/removed_rows.csv"
MAX_LENGTH_RATIO = 2.5   # a copy longer than this many times the original (in words) is junk

parser = argparse.ArgumentParser()
parser.add_argument("--dry-run", action="store_true", help="only print counts, change nothing")
args = parser.parse_args()


def has_no_letters(sentence):
    for character in sentence:
        if character.isalpha():
            return False
    return True


def junk_reason(original, copy):
    # Returns why a copy is junk, or "" if it is fine.
    if has_no_letters(copy):
        return "no letters"
    original_words = len(original.split())
    copy_words = len(copy.split())
    if copy_words > MAX_LENGTH_RATIO * original_words:
        return "too long"
    return ""


removed_rows = []
summary_rows = []

for pivot in ALL_PIVOTS:
    # Load both translators' files for this pivot.
    # Use the untouched copy if this script has run before.
    tables = {}
    for translator in TRANSLATORS:
        data_file = os.path.join(AUGMENTED_DIR, f"{translator}_{pivot}.csv")
        backup_file = os.path.join(AUGMENTED_DIR, f"{translator}_{pivot}.before_filter.csv")
        if os.path.exists(backup_file):
            tables[translator] = pd.read_csv(backup_file, keep_default_na=False)
        else:
            tables[translator] = pd.read_csv(data_file, keep_default_na=False)

    # Find junk copies for each translator: sentence_id -> reason.
    junk = {}
    for translator in TRANSLATORS:
        junk[translator] = {}
        for index, row in tables[translator].iterrows():
            reason = junk_reason(row["text"], row["augmented"])
            if reason != "":
                junk[translator][row["sentence_id"]] = reason

    # Sentences to remove from both files: junk in either translator.
    ids_to_remove = set(junk["opus"].keys()) | set(junk["google"].keys())

    for translator in TRANSLATORS:
        if translator == "opus":
            other = "google"
        else:
            other = "opus"

        df = tables[translator]
        own_junk_count = 0
        paired_count = 0

        for index, row in df.iterrows():
            sentence_id = row["sentence_id"]
            if sentence_id not in ids_to_remove:
                continue
            if sentence_id in junk[translator]:
                reason = junk[translator][sentence_id]
                own_junk_count = own_junk_count + 1
            else:
                reason = f"paired: {other} copy was junk ({junk[other][sentence_id]})"
                paired_count = paired_count + 1
            removed_rows.append({
                "translator": translator,
                "pivot": pivot,
                "sentence_id": sentence_id,
                "label": row["label"],
                "text": row["text"],
                "intermediate": row["intermediate"],
                "augmented": row["augmented"],
                "reason": reason,
            })

        kept_df = df[~df["sentence_id"].isin(ids_to_remove)]
        print(f"[{translator}_{pivot}] own junk {own_junk_count}, removed as pair {paired_count}, kept {len(kept_df)} / {len(df)}")
        summary_rows.append({
            "file": f"{translator}_{pivot}",
            "own_junk": own_junk_count,
            "paired": paired_count,
            "kept": len(kept_df),
        })

        if not args.dry_run:
            data_file = os.path.join(AUGMENTED_DIR, f"{translator}_{pivot}.csv")
            backup_file = os.path.join(AUGMENTED_DIR, f"{translator}_{pivot}.before_filter.csv")
            if not os.path.exists(backup_file):
                shutil.copyfile(data_file, backup_file)
            kept_df.to_csv(data_file, index=False)

total_removed = len(removed_rows)
print(f"Total rows removed across all files: {total_removed}")

if args.dry_run:
    print("Dry run: nothing changed.")
else:
    pd.DataFrame(removed_rows, columns=["translator", "pivot", "sentence_id", "label", "text", "intermediate", "augmented", "reason"]).to_csv(REMOVED_FILE, index=False)
    print(f"Removed rows logged in {REMOVED_FILE}")
    print("Done.")
