"""Turn the raw text in data/raw into training sequences.

Run:  python src/data_processing.py
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SEQUENCES_PATH = ROOT / "data" / "processed" / "sequences.npz"
VOCAB_PATH = ROOT / "models" / "vocab.json"

SEQ_LEN = 10     # how many previous words the model sees
MIN_COUNT = 2    # words rarer than this become <unk>
VAL_SPLIT = 0.1  # share of sentences held out for validation
SEED = 42

# Special tokens always take the first ids, in this order.
PAD, UNK, START = 0, 1, 2
SPECIAL_TOKENS = ["<pad>", "<unk>", "<start>"]


def strip_gutenberg(text):
    """Drop the Project Gutenberg header and licence, if present."""
    start = re.search(r"\*\*\* ?START OF.*?\*\*\*", text, re.S)
    end = re.search(r"\*\*\* ?END OF", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)]


def split_sentences(text):
    """Lowercase text and return one list of words per sentence.

    Always returns at least one list. The last one is empty when the text ends
    with a full stop, which is how prediction knows a new sentence is starting.
    """
    text = text.replace("’", "'").replace("‘", "'").lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\b(mr|mrs|ms|dr|st)\.", r"\1", text)  # not a sentence end
    parts = re.split(r"[.!?]+|\n\s*\n", text)
    return [re.findall(r"[a-z]+(?:'[a-z]+)*", part) for part in parts]


def build_vocab(sentences):
    counts = Counter(word for sentence in sentences for word in sentence)
    words = [word for word, n in counts.most_common() if n >= MIN_COUNT]
    return SPECIAL_TOKENS + words


def encode_context(words, word_to_id):
    """Last SEQ_LEN tokens of a sentence so far, padded on the left."""
    ids = [START] + [word_to_id.get(word, UNK) for word in words]
    ids = ids[-SEQ_LEN:]
    return [PAD] * (SEQ_LEN - len(ids)) + ids


def make_sequences(sentences, word_to_id):
    """One (previous words -> next word) example per known word."""
    contexts, targets = [], []
    for sentence in sentences:
        for i, word in enumerate(sentence):
            if word in word_to_id:  # never teach the model to predict <unk>
                contexts.append(encode_context(sentence[:i], word_to_id))
                targets.append(word_to_id[word])
    return np.array(contexts, dtype="int32"), np.array(targets, dtype="int32")


def main():
    files = sorted(RAW_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {RAW_DIR}")

    sentences = []
    for path in files:
        text = strip_gutenberg(path.read_text(encoding="utf-8-sig"))
        sentences += [s for s in split_sentences(text) if len(s) > 1]

    # Split by sentence so validation text is never seen in training.
    order = np.random.default_rng(SEED).permutation(len(sentences))
    n_val = int(len(sentences) * VAL_SPLIT)
    val = [sentences[i] for i in order[:n_val]]
    train = [sentences[i] for i in order[n_val:]]

    vocab = build_vocab(train)
    word_to_id = {word: i for i, word in enumerate(vocab)}
    x_train, y_train = make_sequences(train, word_to_id)
    x_val, y_val = make_sequences(val, word_to_id)

    SEQUENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SEQUENCES_PATH, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val
    )
    VOCAB_PATH.write_text(json.dumps(vocab), encoding="utf-8")

    print(f"Files: {', '.join(p.name for p in files)}")
    print(f"Sentences: {len(sentences):,}   Vocabulary: {len(vocab):,}")
    print(f"Training examples: {len(x_train):,}   Validation: {len(x_val):,}")


if __name__ == "__main__":
    main()
