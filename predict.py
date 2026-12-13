"""
Predict the sentiment of new text with the trained model.

    python predict.py "This movie was absolutely fantastic"
    python predict.py                      # interactive mode, type text, blank line to quit
"""
import sys
import joblib
from data_loader import clean_text

model = joblib.load("results/model.joblib")


def predict(text):
    cleaned = clean_text(text)
    if not cleaned:
        return "unknown", 0.0
    proba = model.predict_proba([cleaned])[0]
    label = "positive" if proba[1] >= 0.5 else "negative"
    return label, max(proba)


if len(sys.argv) > 1:
    for t in sys.argv[1:]:
        label, conf = predict(t)
        print(f"{label.upper()} ({conf:.0%} confidence): {t}")
else:
    print("Type a sentence (blank line to quit)")
    while True:
        t = input("> ").strip()
        if not t:
            break
        label, conf = predict(t)
        print(f"  -> {label.upper()} ({conf:.0%} confidence)")
