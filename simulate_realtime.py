"""
simulate_realtime.py
----------------------
STEP 2 of the project. This is the "real-time" part.

What this file does (in plain English):
- Pretends to be a live bank/UPI feed: it reads transactions one at a time
  from data/incoming_transactions.csv and processes each one with a short
  delay, exactly like transactions would arrive throughout a real day.
- For each transaction, it uses the trained model (via categorizer.py) to
  predict a category instantly.
- If the model is NOT confident (below 60%), it pauses and asks YOU
  (the human) what the correct category actually is. This is called
  "human-in-the-loop" -- real companies do this so the model keeps
  improving instead of silently making mistakes.
- Every processed transaction (with its final category) is saved into
  results.csv, which generate_report.py later turns into a summary/chart.

How to run:
    python3 simulate_realtime.py
"""

import pandas as pd
import time
import os
from categorizer import categorize

CONFIDENCE_THRESHOLD = 60.0  # below this %, we ask the human to confirm
RESULTS_FILE = "results.csv"
KNOWN_CATEGORIES = ["Food", "Rent", "Travel", "Shopping", "Bills",
                     "Entertainment", "Health", "Education", "Other"]

incoming = pd.read_csv("data/incoming_transactions.csv")
results = []

print("=" * 60)
print(" LIVE TRANSACTION FEED STARTING ")
print("=" * 60)

for _, row in incoming.iterrows():
    description = row["description"]
    amount = row["amount"]

    time.sleep(1.5)  # simulates the delay between real transactions arriving

    predicted_category, confidence = categorize(description)

    print(f"\nNew transaction received: '{description}'  (Rs. {amount})")
    print(f"   -> Model prediction: {predicted_category}  (confidence: {confidence}%)")

    if confidence < CONFIDENCE_THRESHOLD:
        print(f"   Confidence is low (< {CONFIDENCE_THRESHOLD}%) -- needs your review.")
        print(f"   Categories: {', '.join(KNOWN_CATEGORIES)}")
        user_input = input("   Enter the correct category (or press Enter to accept prediction): ").strip()
        final_category = user_input if user_input else predicted_category
        was_corrected = bool(user_input) and user_input != predicted_category
    else:
        final_category = predicted_category
        was_corrected = False

    results.append({
        "description": description,
        "amount": amount,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "final_category": final_category,
        "was_corrected_by_user": was_corrected
    })

    print(f"   Saved as category: {final_category}")

# Save all results to results.csv (create it fresh each run)
results_df = pd.DataFrame(results)
results_df.to_csv(RESULTS_FILE, index=False)

print("\n" + "=" * 60)
print(f" Done! Processed {len(results_df)} transactions.")
print(f" Results saved to {RESULTS_FILE}")
print(" Now run: python3 generate_report.py")
print("=" * 60)
