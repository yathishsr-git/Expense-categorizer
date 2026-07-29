"""
train_model.py
----------------
STEP 1 of the project.

What this file does (in plain English):
- Reads the sample transactions in data/transactions.csv
  (each row = a transaction description + the correct category)
- Teaches a simple machine learning model to recognize which words
  usually belong to which category (e.g. "Swiggy", "Zomato" -> Food)
- Saves the trained model to disk (model.pkl) so other scripts can reuse it
  without retraining every time.

You only need to run this file ONCE (or again later if you add more
training data to data/transactions.csv).

How to run:
    python3 train_model.py
"""

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the training data
df = pd.read_csv("data/transactions.csv")
print(f"Loaded {len(df)} sample transactions across {df['category'].nunique()} categories.")

X = df["description"]
y = df["category"]

# 2. Split into training data and testing data (to check accuracy honestly)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build the model pipeline:
#    TF-IDF -> converts text into numbers based on important words
#    MultinomialNB -> a simple, fast, well-known text classification algorithm
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
    ("classifier", MultinomialNB(alpha=0.05))
])

# 4. Train the model
model.fit(X_train, y_train)

# 5. Check how well it performs on unseen data
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel accuracy on test data: {accuracy * 100:.1f}%\n")
print("Detailed performance per category:")
print(classification_report(y_test, predictions, zero_division=0))

# 6. Now that we've honestly measured accuracy on unseen data, retrain the
#    model one more time using ALL the data (not just 80%) so the final
#    saved model is as accurate as possible. This is standard practice
#    when you don't have a huge amount of training data.
model.fit(X, y)

# 7. Save the trained model to a file called model.pkl
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as model.pkl -- you're ready to run simulate_realtime.py")
