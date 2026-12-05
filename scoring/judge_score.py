# judge_score.py
#
# Experiment 2, part A: scores every (original, TBA version) pair with
# TANGO's Llama judge.
#
# This is a rewrite of TANGO's berteval.py. It keeps what defines the judge:
#   - the same model: meta-llama/Llama-3.2-1B (the base model, not Instruct)
#   - the same prompt, word for word
#   - the same batch size (32), input limit (512 tokens), reply limit (50 tokens)
#   - the same rule for reading the scores out of the reply (the same regex)
# and changes how it runs:
#   - greedy decoding (do_sample=False), so the same pair always gets the same
#     scores. The model's built-in setting samples at random, and TANGO's script
#     did not turn that off. This is a deviation to state in the write-up.
#   - only the model's reply is searched for scores, not the prompt as well.
#   - a reply whose numbers can't be read (e.g. "Error: 1.5.") is counted as
#     unparsed instead of crashing the script.
#   - it reads our files (data/augmented/<condition>.csv) and keeps the real
#     sentence_id, so scores can be matched to sentences later.
#   - it saves progress and can continue after a crash.
#
# For each condition it writes data/judge/judge_<condition>.csv with:
#   sentence_id, label, text, augmented, semantic, error, diversity, parsed, reply
#     semantic / error / diversity = the three scores (0-100), empty if unparsed
#     parsed = True if all three scores were found
#     reply  = the model's raw reply, for checking unparsed rows by hand
#
# With --removed it also scores the junk rows we removed earlier
# (data/augmented/removed_rows.csv) into data/judge/judge_removed.csv.
# A useful judge should give those clearly low semantic scores.
#
# Time and unparsed counts go to data/judge/timing_judge.csv.
#
# The model is gated on Hugging Face. Before the first run:
#   1. accept the license at https://huggingface.co/meta-llama/Llama-3.2-1B
#   2. log in once:  hf auth login
#
# Usage:
#   python scoring/judge_score.py --limit 320 --conditions opus_de   # timing test: first 320 pairs
#   python scoring/judge_score.py                                    # all 12 conditions
#   python scoring/judge_score.py --conditions opus_ar google_ar     # only some conditions
#   python scoring/judge_score.py --removed                          # only the removed junk rows

import argparse
import os
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "meta-llama/Llama-3.2-1B"
BATCH_SIZE = 32
MAX_INPUT_TOKENS = 512
MAX_REPLY_TOKENS = 50
SAVE_EVERY = 20   # save progress every N batches

AUGMENTED_DIR = "data/augmented"
REMOVED_FILE = "data/augmented/removed_rows.csv"
OUT_DIR = "data/judge"
TIMING_FILE = "data/judge/timing_judge.csv"

ALL_CONDITIONS = []
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        ALL_CONDITIONS.append(f"{translator}_{pivot}")

# TANGO's prompt, copied exactly from berteval.py (including the blank first line).
PROMPT_TEMPLATE = """
You are evaluating the quality of a sentence augmentation.
Given the original sentence and its augmented version, provide three scores:
1. **Semantic Preservation (0-100):** How well does the augmented sentence preserve the original meaning?
2. **Error Severity (0-100):** How incorrect is the augmentation? (Higher means more incorrect)
3. **Diversity Score (0-100):** How different is the augmentation structurally while still being valid?

Return scores in the format: `Semantic: X, Error: Y, Diversity: Z`.

Original: "{original}"
Augmented: "{augmented}"

Scores:
"""

# TANGO's rule for reading the scores, copied exactly from berteval.py.
SCORE_PATTERN = r"Semantic:\s*([\d.]+),\s*Error:\s*([\d.]+),\s*Diversity:\s*([\d.]+)"

parser = argparse.ArgumentParser()
parser.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS, help="conditions to score")
parser.add_argument("--limit", type=int, default=None, help="only score the first N pairs of each condition")
parser.add_argument("--removed", action="store_true", help="score only the removed junk rows")
args = parser.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

print("Loading", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Llama has no padding token; use the end token, and pad on the left so every
# prompt ends right where the reply starts.
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
model = model.to(device)
model.eval()


def to_number(text):
    # "85" -> 85.0, "85." -> 85.0 (a full stop after the number is common).
    # Returns None if it still isn't a number, e.g. "1.5.2".
    text = text.rstrip(".")
    try:
        return float(text)
    except ValueError:
        return None


def score_batch(originals, augmenteds):
    # Returns one (semantic, error, diversity, parsed, reply) tuple per pair.
    prompts = []
    for original, augmented in zip(originals, augmenteds):
        prompts.append(PROMPT_TEMPLATE.format(original=original, augmented=augmented))

    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_TOKENS)
    inputs = inputs.to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_REPLY_TOKENS,
            do_sample=False,       # greedy: always pick the most likely next token
            temperature=None,      # these two only matter when sampling; clearing
            top_p=None,            # them stops a warning about unused settings
            pad_token_id=tokenizer.eos_token_id,
        )

    # Keep only the newly generated tokens (the reply), not the prompt.
    prompt_length = inputs["input_ids"].shape[1]
    reply_tokens = outputs[:, prompt_length:]
    replies = tokenizer.batch_decode(reply_tokens, skip_special_tokens=True)

    results = []
    for reply in replies:
        semantic = None
        error = None
        diversity = None
        match = re.search(SCORE_PATTERN, reply)
        if match:
            semantic = to_number(match.group(1))
            error = to_number(match.group(2))
            diversity = to_number(match.group(3))
        parsed = semantic is not None and error is not None and diversity is not None
        if not parsed:
            semantic = None
            error = None
            diversity = None
        results.append((semantic, error, diversity, parsed, reply))
    return results


def score_file(input_file, out_file, name):
    # Scores every row of input_file and writes out_file.
    # Rows need the columns: sentence_id, label, text, augmented.
    # Extra columns (e.g. translator, pivot, reason in removed_rows.csv) are kept.
    if os.path.exists(out_file):
        print(f"[{name}] {out_file} already exists, skipping")
        return

    input_df = pd.read_csv(input_file, keep_default_na=False)
    if args.limit is not None:
        input_df = input_df.head(args.limit)
    input_rows = input_df.to_dict("records")

    # Continue from saved progress, if there is any.
    partial_file = out_file.replace(".csv", ".partial.csv")
    done_rows = []
    if os.path.exists(partial_file):
        done_rows = pd.read_csv(partial_file, keep_default_na=False).to_dict("records")
        print(f"[{name}] resuming: {len(done_rows)} pairs already scored")

    start_time = time.time()
    batches_this_session = 0

    for start in range(len(done_rows), len(input_rows), BATCH_SIZE):
        batch_rows = input_rows[start:start + BATCH_SIZE]
        originals = []
        augmenteds = []
        for row in batch_rows:
            originals.append(row["text"])
            augmenteds.append(row["augmented"])

        batch_results = score_batch(originals, augmenteds)

        for row, result in zip(batch_rows, batch_results):
            semantic, error, diversity, parsed, reply = result
            out_row = dict(row)
            out_row["semantic"] = semantic
            out_row["error"] = error
            out_row["diversity"] = diversity
            out_row["parsed"] = parsed
            out_row["reply"] = reply
            done_rows.append(out_row)

        batches_this_session = batches_this_session + 1
        print(f"  [{name}] {len(done_rows)} / {len(input_rows)}", end="\r")
        if batches_this_session % SAVE_EVERY == 0:
            pd.DataFrame(done_rows).to_csv(partial_file, index=False)
    print()

    seconds = time.time() - start_time
    out_df = pd.DataFrame(done_rows)
    out_df.to_csv(out_file, index=False)
    if os.path.exists(partial_file):
        os.remove(partial_file)

    unparsed = 0
    for row in done_rows:
        if not row["parsed"]:
            unparsed = unparsed + 1
    print(f"[{name}] saved {out_file}")
    print(f"[{name}] took {seconds:.0f} s this session, unparsed replies: {unparsed} / {len(done_rows)} ({unparsed / len(done_rows):.1%})")

    timing_row = pd.DataFrame([{
        "name": name,
        "pairs": len(done_rows),
        "batches_this_session": batches_this_session,
        "seconds_this_session": round(seconds, 1),
        "unparsed": unparsed,
    }])
    write_header = not os.path.exists(TIMING_FILE)
    timing_row.to_csv(TIMING_FILE, mode="a", header=write_header, index=False)


if args.removed:
    if args.limit is not None:
        out_file = os.path.join(OUT_DIR, f"judge_removed_limit{args.limit}.csv")
    else:
        out_file = os.path.join(OUT_DIR, "judge_removed.csv")
    score_file(REMOVED_FILE, out_file, "removed")
else:
    for condition in args.conditions:
        input_file = os.path.join(AUGMENTED_DIR, f"{condition}.csv")
        if args.limit is not None:
            out_file = os.path.join(OUT_DIR, f"judge_{condition}_limit{args.limit}.csv")
        else:
            out_file = os.path.join(OUT_DIR, f"judge_{condition}.csv")
        score_file(input_file, out_file, condition)

print("Done.")
