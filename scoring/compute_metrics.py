# compute_metrics.py
#
# Experiment 2, part A: the reference-based scores the Llama judge is compared
# against. For every (original, TBA version) pair it computes:
#   bleu                 word n-gram overlap (0-1)
#   meteor               word overlap that also credits stems and synonyms (0-1)
#   rouge1_f1            single-word overlap, F1 (0-1)
#   embedding_similarity cosine similarity of all-MiniLM-L6-v2 sentence embeddings
#                        (about -1 to 1; higher = closer in meaning)
#
# The metric calls are copied from TANGO's ResultViz.ipynb (cell 3):
#   BLEU:   nltk sentence_bleu, words split on spaces, smoothing method 1
#   METEOR: nltk meteor_score, words split on spaces
#   ROUGE:  rouge package, rouge-1 F
#   Embedding similarity: SentenceTransformer("all-MiniLM-L6-v2"), cosine
#
# One change from TANGO: before BLEU, METEOR and ROUGE, both sentences are put
# in the same format (lowercase, punctuation split off by spaces). SST text is
# already like that ("a bland , obnoxious ...") but back-translations are not
# ("A bland, disgusting ..."), so without this, "bland" and "bland," would
# count as different words and every TBA version would lose points for
# formatting rather than wording. Embedding similarity uses the raw text, as
# in TANGO; the embedding model handles case and punctuation itself.
#
# For each condition it writes data/metrics/metrics_<condition>.csv with:
#   sentence_id, label, text, augmented, bleu, meteor, rouge1_f1, embedding_similarity
#
# With --removed it scores the junk rows removed earlier
# (data/augmented/removed_rows.csv) into data/metrics/metrics_removed.csv,
# for the same known-bad check as the judge.
#
# Usage:
#   python scoring/compute_metrics.py                       # all 12 conditions
#   python scoring/compute_metrics.py --conditions opus_de  # only some conditions
#   python scoring/compute_metrics.py --removed             # only the removed junk rows

import argparse
import os
import time

import nltk
import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge import Rouge
from sentence_transformers import SentenceTransformer

AUGMENTED_DIR = "data/augmented"
REMOVED_FILE = "data/augmented/removed_rows.csv"
OUT_DIR = "data/metrics"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 256

ALL_CONDITIONS = []
for translator in ["opus", "google"]:
    for pivot in ["de", "fr", "zh", "hu", "ar", "ml"]:
        ALL_CONDITIONS.append(f"{translator}_{pivot}")

parser = argparse.ArgumentParser()
parser.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS, help="conditions to score")
parser.add_argument("--removed", action="store_true", help="score only the removed junk rows")
args = parser.parse_args()

os.makedirs(OUT_DIR, exist_ok=True)

# METEOR looks up synonyms in WordNet. This downloads it the first time only.
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
print("Loading", EMBEDDING_MODEL)
embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

rouge = Rouge()
smoothie = SmoothingFunction().method1


def same_format(sentence):
    # Lowercase, turn SST's bracket codes back into brackets, and put spaces
    # around every punctuation mark, so both sentences split into words the same way.
    #   "A bland, disgusting film."  ->  "a bland , disgusting film ."
    sentence = sentence.lower()
    sentence = sentence.replace("-lrb-", "(").replace("-rrb-", ")")
    spaced = ""
    for character in sentence:
        if character.isalnum() or character == " ":
            spaced = spaced + character
        else:
            spaced = spaced + " " + character + " "
    return " ".join(spaced.split())


def score_file(input_file, out_file, name):
    if os.path.exists(out_file):
        print(f"[{name}] {out_file} already exists, skipping")
        return

    start_time = time.time()
    df = pd.read_csv(input_file, keep_default_na=False)
    originals = df["text"].tolist()
    augmenteds = df["augmented"].tolist()

    # Embedding similarity, on the raw text. Embeddings are normalized to
    # length 1, so the cosine similarity is just the sum of element-wise products.
    original_embeddings = embedding_model.encode(originals, batch_size=EMBEDDING_BATCH_SIZE, normalize_embeddings=True, convert_to_tensor=True)
    augmented_embeddings = embedding_model.encode(augmenteds, batch_size=EMBEDDING_BATCH_SIZE, normalize_embeddings=True, convert_to_tensor=True)
    similarities = (original_embeddings * augmented_embeddings).sum(dim=1).tolist()

    bleu_scores = []
    meteor_scores = []
    rouge_scores = []
    for number in range(len(df)):
        original_words = same_format(originals[number]).split()
        augmented_words = same_format(augmenteds[number]).split()

        bleu = sentence_bleu([original_words], augmented_words, smoothing_function=smoothie)
        meteor = meteor_score([original_words], augmented_words)

        # The rouge package raises an error on an empty sentence; record None then.
        try:
            rouge_result = rouge.get_scores(" ".join(augmented_words), " ".join(original_words))
            rouge1_f1 = rouge_result[0]["rouge-1"]["f"]
        except ValueError:
            rouge1_f1 = None

        bleu_scores.append(bleu)
        meteor_scores.append(meteor)
        rouge_scores.append(rouge1_f1)

        if number % 500 == 0:
            print(f"  [{name}] {number} / {len(df)}", end="\r")
    print()

    out_df = df.copy()
    out_df["bleu"] = bleu_scores
    out_df["meteor"] = meteor_scores
    out_df["rouge1_f1"] = rouge_scores
    out_df["embedding_similarity"] = similarities
    out_df.to_csv(out_file, index=False)

    seconds = time.time() - start_time
    print(f"[{name}] saved {out_file} ({len(out_df)} pairs, {seconds:.0f} s)")
    print(f"[{name}] means: BLEU {out_df['bleu'].mean():.3f}, METEOR {out_df['meteor'].mean():.3f}, "
          f"ROUGE-1 F1 {out_df['rouge1_f1'].mean():.3f}, embedding similarity {out_df['embedding_similarity'].mean():.3f}")


if args.removed:
    score_file(REMOVED_FILE, os.path.join(OUT_DIR, "metrics_removed.csv"), "removed")
else:
    for condition in args.conditions:
        input_file = os.path.join(AUGMENTED_DIR, f"{condition}.csv")
        out_file = os.path.join(OUT_DIR, f"metrics_{condition}.csv")
        score_file(input_file, out_file, condition)

print("Done.")
