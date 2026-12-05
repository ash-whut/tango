# translate_opus.py
#
# Back-translates the SST-2 training pool with Opus-MT (Helsinki-NLP models):
#   English -> pivot language -> English
#
# For each pivot language it writes one file to data/augmented/:
#   opus_<pivot>.csv  with columns:
#     sentence_id, text, label, intermediate, augmented, unchanged,
#     intermediate_hit_cap, augmented_hit_cap
#
#   intermediate = the sentence in the pivot language
#   augmented    = the sentence translated back into English
#   unchanged    = True if the augmented sentence is the same as the original
#                  (ignoring capitalization and punctuation)
#   *_hit_cap    = True if that translation was cut off by the length cap
#                  (usually a sign the model got stuck repeating itself)
#
# Translations use the models' default decoding settings, as in the paper,
# with one change: each output is capped at 3 times the input length
# (see translate_list below for why).
#
# The English -> Chinese and English -> Arabic models can output several
# language varieties, so their model cards require a target-language tag at
# the start of every input sentence (for example ">>ara<< the film is great").
# Without it, the smoke test produced made-up Arabic and half-dropped Chinese.
# TANGO did not add these tags; we do, and state it as a correction.
#
# Usage:
#   python dataset/translate_opus.py                    # all pivots, full pool
#   python dataset/translate_opus.py --limit 50         # smoke test: first 50 sentences
#   python dataset/translate_opus.py --pivots de fr     # only some pivots
#
# A pivot whose output file already exists is skipped, so the script can be
# rerun after a crash. Delete the file to redo a pivot.

import argparse
import os
import time

# Let PyTorch grow GPU memory blocks in place instead of making a new, slightly
# bigger block at every translation step. Without this, unused old blocks pile
# up until the GPU looks full, and PyTorch prints "memory allocation failed
# with OOM" warnings while it cleans up. This must be set before torch is imported.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer

ALL_PIVOTS = ["de", "fr", "zh", "hu", "ar", "ml"]
BATCH_SIZE = 32
MAX_LENGTH = 512         # longest input we pass to a model, in tokens
MODEL_MAX_TOKENS = 512   # longest output these models can produce, in tokens
INPUT_FILE = "data/sst2_train_pool.csv"
OUT_DIR = "data/augmented"
TIMING_FILE = "data/augmented/timing_opus.csv"

# Target-language tags for the English -> pivot models that need one.
# Only the forward direction needs a tag; the pivot -> English models
# always output English.
TARGET_TAGS = {
    "zh": ">>cmn_Hans<<",   # Mandarin Chinese, simplified characters
    "ar": ">>ara<<",        # Standard Arabic
}

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="only translate the first N sentences")
parser.add_argument("--pivots", nargs="+", default=ALL_PIVOTS, help="pivot languages to run")
args = parser.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load the training pool.
pool_df = pd.read_csv(INPUT_FILE)
if args.limit is not None:
    pool_df = pool_df.head(args.limit)
english_sentences = pool_df["text"].tolist()
print("Sentences to translate:", len(english_sentences))


def translate_list(sentences, tokenizer, model):
    # Translate a list of sentences in batches.
    # Returns two lists:
    #   translations - the translated sentences
    #   hit_cap      - True for each translation that was cut off by the length cap
    translations = []
    hit_cap = []
    for start in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[start:start + BATCH_SIZE]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
        inputs = inputs.to(device)

        # Cap the output length at 3 times the length of the longest input in
        # the batch. Some translations get stuck repeating themselves; without
        # a cap they run to 512 tokens, fill the GPU, and slow everything down.
        input_length = inputs["input_ids"].shape[1]
        max_output_tokens = 3 * input_length

        # The models have position slots for only 512 tokens. Asking for more
        # crashes CUDA ("srcIndex < srcSelectDimSize"), which happened when a
        # long Chinese sentence made 3 x input length go above 512.
        if max_output_tokens > MODEL_MAX_TOKENS:
            max_output_tokens = MODEL_MAX_TOKENS

        # For translation models, max_length counts only the output tokens.
        # Passing it here replaces the model's built-in default of 512.
        # (Passing max_new_tokens instead works too, but prints a warning
        # for every batch because both settings are then present.)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=max_output_tokens)

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        translations.extend(decoded)

        # A translation that finished normally ends with an end token or padding.
        # If its last token is something else, it was cut off by the cap.
        for output in outputs:
            last_token = output[-1].item()
            was_cut_off = last_token != tokenizer.eos_token_id and last_token != tokenizer.pad_token_id
            hit_cap.append(was_cut_off)

        print(f"  translated {min(start + BATCH_SIZE, len(sentences))} / {len(sentences)}", end="\r")
    print()
    return translations, hit_cap


def simplify(sentence):
    # Lowercase and keep only letters, digits and spaces, so we can compare
    # sentences while ignoring capitalization and punctuation.
    kept = ""
    for character in sentence.lower():
        if character.isalnum() or character == " ":
            kept = kept + character
    return " ".join(kept.split())


for pivot in args.pivots:
    if args.limit is not None:
        out_file = os.path.join(OUT_DIR, f"opus_{pivot}_limit{args.limit}.csv")
    else:
        out_file = os.path.join(OUT_DIR, f"opus_{pivot}.csv")

    if os.path.exists(out_file):
        print(f"[{pivot}] {out_file} already exists, skipping")
        continue

    print(f"[{pivot}] loading models")
    forward_name = f"Helsinki-NLP/opus-mt-en-{pivot}"
    backward_name = f"Helsinki-NLP/opus-mt-{pivot}-en"
    forward_tokenizer = MarianTokenizer.from_pretrained(forward_name)
    forward_model = MarianMTModel.from_pretrained(forward_name).to(device)
    backward_tokenizer = MarianTokenizer.from_pretrained(backward_name)
    backward_model = MarianMTModel.from_pretrained(backward_name).to(device)

    start_time = time.time()

    # Add the target-language tag in front of each sentence, if this pivot needs one.
    if pivot in TARGET_TAGS:
        tag = TARGET_TAGS[pivot]
        print(f"[{pivot}] adding target-language tag {tag}")
        forward_inputs = []
        for sentence in english_sentences:
            forward_inputs.append(tag + " " + sentence)
    else:
        forward_inputs = english_sentences

    print(f"[{pivot}] English -> {pivot}")
    intermediate_sentences, intermediate_hit_cap = translate_list(forward_inputs, forward_tokenizer, forward_model)

    print(f"[{pivot}] {pivot} -> English")
    augmented_sentences, augmented_hit_cap = translate_list(intermediate_sentences, backward_tokenizer, backward_model)

    seconds = time.time() - start_time

    # Mark copies that came back the same as the original.
    unchanged_flags = []
    for original, augmented in zip(english_sentences, augmented_sentences):
        unchanged_flags.append(simplify(original) == simplify(augmented))

    out_df = pool_df.copy()
    out_df["intermediate"] = intermediate_sentences
    out_df["augmented"] = augmented_sentences
    out_df["unchanged"] = unchanged_flags
    out_df["intermediate_hit_cap"] = intermediate_hit_cap
    out_df["augmented_hit_cap"] = augmented_hit_cap
    out_df.to_csv(out_file, index=False)

    unchanged_share = sum(unchanged_flags) / len(unchanged_flags)
    forward_cap_share = sum(intermediate_hit_cap) / len(intermediate_hit_cap)
    backward_cap_share = sum(augmented_hit_cap) / len(augmented_hit_cap)
    print(f"[{pivot}] saved {out_file}")
    print(f"[{pivot}] took {seconds:.0f} s, unchanged copies: {unchanged_share:.1%}")
    print(f"[{pivot}] cut off by the length cap: {forward_cap_share:.1%} going out, {backward_cap_share:.1%} coming back")

    # Record the time taken, for the practicality analysis.
    timing_row = pd.DataFrame([{
        "translator": "opus",
        "pivot": pivot,
        "sentences": len(english_sentences),
        "seconds": round(seconds, 1),
    }])
    write_header = not os.path.exists(TIMING_FILE)
    timing_row.to_csv(TIMING_FILE, mode="a", header=write_header, index=False)

    # Free GPU memory before loading the next pair of models.
    del forward_model, backward_model
    if device == "cuda":
        torch.cuda.empty_cache()

print("Done.")
