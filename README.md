# next-word_predictor

Suggests the next word as you type. An LSTM model (TensorFlow/Keras) trained on
*The Adventures of Sherlock Holmes*, with a small Flask web app.

## Setup (Windows PowerShell, Python 3.12)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

The raw text is not in git. Save the
[plain text of the book](https://www.gutenberg.org/ebooks/1661) (or any other
`.txt` files) in `data/raw`, then run:

```powershell
python src/data_processing.py   # writes data/processed/sequences.npz and models/vocab.json
python src/train.py             # writes models/next_word.keras
```

Training takes roughly half an hour on a laptop CPU. Always run both steps when
the text changes, because the model and vocabulary must match.

## Use

```powershell
python src/predict.py "I have no"
python app/app.py               # then open http://127.0.0.1:5000
```

## Results

Measured on 10% of sentences held out from training, counting only words in the
4,165-entry vocabulary:

| Model | Next word is the top guess | Next word is in the top 5 |
| --- | --- | --- |
| Always guess the most common words | 5.9% | 17.3% |
| Most common word after the previous one | 15.5% | 34.1% |
| **LSTM (this project)** | **17.0%** | **37.0%** |

The same held-out sentences were used to decide when to stop training, so the
LSTM's scores may be slightly optimistic. One book is a small training set; more
text in `data/raw` is the most likely way to improve it.
