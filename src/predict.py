"""Suggest the next word for a piece of text.

Run:  python src/predict.py "I have no"
"""
import json
import sys

import keras
import numpy as np

from data_processing import (
    ROOT, SPECIAL_TOKENS, VOCAB_PATH, encode_context, split_sentences,
)

MODEL_PATH = ROOT / "models" / "next_word.keras"


class NextWordPredictor:
    def __init__(self):
        if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
            raise FileNotFoundError(
                "No trained model. Run src/data_processing.py, then src/train.py."
            )
        self.model = keras.models.load_model(MODEL_PATH)
        self.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        self.word_to_id = {word: i for i, word in enumerate(self.vocab)}

    def predict(self, text, top_k=5):
        """Return the top_k likeliest next words as (word, probability) pairs."""
        current_sentence = split_sentences(text)[-1]
        context = np.array([encode_context(current_sentence, self.word_to_id)])
        probs = self.model(context, training=False).numpy()[0]
        probs[: len(SPECIAL_TOKENS)] = 0  # never suggest <pad>, <unk> or <start>
        best = np.argsort(probs)[::-1][:top_k]
        return [(self.vocab[i], float(probs[i])) for i in best]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python src/predict.py "some text"')
    for word, prob in NextWordPredictor().predict(" ".join(sys.argv[1:])):
        print(f"{word:<15} {prob:.1%}")
