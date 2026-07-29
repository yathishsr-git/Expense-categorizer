"""
categorizer.py
----------------
A small helper module (not meant to be run directly).

It loads the trained model (model.pkl) once, and gives you one function:

    categorize(description) -> (predicted_category, confidence_percent)

Both simulate_realtime.py and generate_report.py use this file so the
category-prediction logic lives in ONE place.
"""

import pickle

with open("model.pkl", "rb") as f:
    _model = pickle.load(f)


def categorize(description: str):
    """
    Given a transaction description (e.g. "Swiggy Order Bangalore"),
    returns a tuple: (predicted_category, confidence_percent)
    """
    probabilities = _model.predict_proba([description])[0]
    classes = _model.classes_

    best_index = probabilities.argmax()
    predicted_category = classes[best_index]
    confidence = probabilities[best_index] * 100

    return predicted_category, round(confidence, 1)
