"""Web app for the next-word predictor.

Run:  python app/app.py   then open http://127.0.0.1:5000
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import NextWordPredictor  # noqa: E402

app = Flask(__name__)
predictor = NextWordPredictor()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str):
        return jsonify(error='Send JSON like {"text": "I have no"}'), 400
    # Only the current sentence matters, so the tail of a long text is enough.
    suggestions = predictor.predict(text[-2000:])
    return jsonify(suggestions=[{"word": w, "prob": p} for w, p in suggestions])


if __name__ == "__main__":
    app.run()
