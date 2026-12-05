# translate_google.py
#
# Back-translates the SST-2 training pool with Google Translate through the
# unofficial googletrans library (version 4.0.2, which is async):
#   English -> pivot language -> English
#
# For each pivot language it writes one file to data/augmented/:
#   google_<pivot>.csv  with the same columns as dataset/translate_opus.py:
#     sentence_id, text, label, intermediate, augmented, unchanged
#
# Google can rate-limit or block us, so this script:
#   - translates one sentence at a time with a short pause between calls,
#   - retries a failed call a few times, waiting longer each time,
#   - saves progress to a .partial.csv file every SAVE_EVERY sentences,
#     and continues from it if the script is restarted.
# A sentence that still fails after all retries is left empty and counted.
#
# Usage:
#   python dataset/translate_google.py                  # all pivots, full pool
#   python dataset/translate_google.py --limit 50       # smoke test: first 50 sentences
#   python dataset/translate_google.py --pivots de fr   # only some pivots

import argparse
import asyncio
import os
import time

import pandas as pd
from googletrans import Translator

ALL_PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
INPUT_FILE = "data/sst2_train_pool.csv"
OUT_DIR = "data/augmented"
TIMING_FILE = "data/augmented/timing_google.csv"

PAUSE_SECONDS = 0.2   # wait between calls, to be gentle with Google
MAX_RETRIES = 5       # tries per call before giving up
SAVE_EVERY = 200      # save progress every N sentences

# googletrans uses "zh-cn" for Simplified Chinese. The other codes match.
GOOGLE_CODES = {"de": "de", "fr": "fr", "zh": "zh-cn", "hu": "hu", "ar": "ar", "ml": "ml"}

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="only translate the first N sentences")
parser.add_argument("--pivots", nargs="+", default=ALL_PIVOTS, help="pivot languages to run")
args = parser.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)

pool_df = pd.read_csv(INPUT_FILE)
if args.limit is not None:
    pool_df = pool_df.head(args.limit)
print("Sentences to translate:", len(pool_df))


def simplify(sentence):
    # Lowercase and keep only letters, digits and spaces, so we can compare
    # sentences while ignoring capitalization and punctuation.
    kept = ""
    for character in sentence.lower():
        if character.isalnum() or character == " ":
            kept = kept + character
    return " ".join(kept.split())


async def translate_one(translator, sentence, source, target):
    # Translate one sentence. Retry on errors, waiting 1, 2, 4, 8... seconds.
    # Returns None if every try fails.
    for attempt in range(MAX_RETRIES):
        try:
            result = await translator.translate(sentence, src=source, dest=target)
            return result.text
        except Exception as error:
            wait = 2 ** attempt
            print(f"\n  error ({error}), retrying in {wait} s")
            await asyncio.sleep(wait)
    return None


async def main():
    translator = Translator()

    for pivot in args.pivots:
        code = GOOGLE_CODES[pivot]

        if args.limit is not None:
            out_file = os.path.join(OUT_DIR, f"google_{pivot}_limit{args.limit}.csv")
        else:
            out_file = os.path.join(OUT_DIR, f"google_{pivot}.csv")
        partial_file = out_file.replace(".csv", ".partial.csv")

        if os.path.exists(out_file):
            print(f"[{pivot}] {out_file} already exists, skipping")
            continue

        # Continue from saved progress, if there is any.
        done_rows = []
        done_ids = set()
        if os.path.exists(partial_file):
            partial_df = pd.read_csv(partial_file, keep_default_na=False)
            done_rows = partial_df.to_dict("records")
            for row in done_rows:
                done_ids.add(row["sentence_id"])
            print(f"[{pivot}] resuming: {len(done_ids)} sentences already done")

        start_time = time.time()
        calls_made = 0

        for index, row in pool_df.iterrows():
            if row["sentence_id"] in done_ids:
                continue

            intermediate = await translate_one(translator, row["text"], "en", code)
            calls_made = calls_made + 1
            await asyncio.sleep(PAUSE_SECONDS)

            augmented = None
            if intermediate is not None:
                augmented = await translate_one(translator, intermediate, code, "en")
                calls_made = calls_made + 1
                await asyncio.sleep(PAUSE_SECONDS)

            # Store empty strings for failed translations.
            if intermediate is None:
                intermediate = ""
            if augmented is None:
                augmented = ""

            done_rows.append({
                "sentence_id": row["sentence_id"],
                "text": row["text"],
                "label": row["label"],
                "intermediate": intermediate,
                "augmented": augmented,
            })

            print(f"  [{pivot}] {len(done_rows)} / {len(pool_df)}", end="\r")

            if len(done_rows) % SAVE_EVERY == 0:
                pd.DataFrame(done_rows).to_csv(partial_file, index=False)

        print()
        seconds = time.time() - start_time

        out_df = pd.DataFrame(done_rows)
        out_df = out_df.sort_values("sentence_id").reset_index(drop=True)

        # Mark copies that came back the same as the original.
        # Failed translations (empty) are not counted as unchanged.
        unchanged_flags = []
        failed_count = 0
        for original, augmented in zip(out_df["text"], out_df["augmented"]):
            if augmented == "":
                failed_count = failed_count + 1
                unchanged_flags.append(False)
            else:
                unchanged_flags.append(simplify(original) == simplify(augmented))
        out_df["unchanged"] = unchanged_flags

        out_df.to_csv(out_file, index=False)
        if os.path.exists(partial_file):
            os.remove(partial_file)

        unchanged_share = sum(unchanged_flags) / len(unchanged_flags)
        print(f"[{pivot}] saved {out_file}")
        print(f"[{pivot}] took {seconds:.0f} s for {calls_made} calls in this session")
        print(f"[{pivot}] unchanged copies: {unchanged_share:.1%}, failed translations: {failed_count}")

        # Record the time and calls, for the practicality analysis.
        timing_row = pd.DataFrame([{
            "translator": "google",
            "pivot": pivot,
            "sentences": len(out_df),
            "calls_this_session": calls_made,
            "seconds_this_session": round(seconds, 1),
            "failed": failed_count,
        }])
        write_header = not os.path.exists(TIMING_FILE)
        timing_row.to_csv(TIMING_FILE, mode="a", header=write_header, index=False)

    print("Done.")


asyncio.run(main())
