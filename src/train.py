"""Train the LSTM next-word model.

Run:  python src/train.py   (after src/data_processing.py)
"""
import json

import keras
import numpy as np
from keras import layers

from data_processing import ROOT, SEED, SEQ_LEN, SEQUENCES_PATH, VOCAB_PATH

MODEL_PATH = ROOT / "models" / "next_word.keras"
EPOCHS = 30  # upper limit; early stopping normally ends training sooner
BATCH_SIZE = 128


def build_model(vocab_size):
    model = keras.Sequential(
        [
            keras.Input(shape=(SEQ_LEN,), dtype="int32"),
            layers.Embedding(vocab_size, 128, mask_zero=True),
            layers.Dropout(0.3),
            layers.LSTM(192),
            layers.Dropout(0.4),
            layers.Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5"),
        ],
    )
    return model


def main():
    if not SEQUENCES_PATH.exists():
        raise SystemExit("Run src/data_processing.py first.")

    keras.utils.set_random_seed(SEED)
    data = np.load(SEQUENCES_PATH)
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))

    model = build_model(len(vocab))
    model.summary()
    model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.5),
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        ],
    )

    scores = model.evaluate(data["x_val"], data["y_val"], verbose=0, return_dict=True)
    print("Validation:", {name: round(value, 4) for name, value in scores.items()})
    model.save(MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
