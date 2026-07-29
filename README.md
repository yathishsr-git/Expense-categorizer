# Real-Time Expense Categorizer

A Python machine learning project that automatically categorizes financial transactions in real time, with a human-in-the-loop review step for low-confidence predictions.

## What it does

1. **Trains a classifier** on sample transaction data (merchant name + amount) to predict spending category
2. **Simulates a live transaction feed**, categorizing each transaction as it "arrives"
3. **Flags low-confidence predictions** (below 60%) and asks for manual review instead of guessing
4. **Generates a spending report** with a category breakdown chart and summary stats

## Results

- Trained across 8 spending categories (Bills, Rent, Food, Shopping, Travel, Entertainment, Health, Education)
- **93.3%** of transactions in the live simulation were categorized correctly with zero human input
- Remaining edge cases were flagged for manual review rather than silently mis-categorized

## Tech stack

- Python
- scikit-learn (classification model)
- pandas (data handling)
- matplotlib (report charts)

## How to run it

```bash
pip install pandas scikit-learn matplotlib

python train_model.py            # trains the model, saves model.pkl
python simulate_realtime.py      # runs the live transaction simulation
python generate_report.py        # generates spending_chart.png and report.html
```

Open `report.html` in a browser to view the full spending summary.

## Project structure

```
expense_categorizer/
├── train_model.py          # trains the classifier
├── categorizer.py          # categorization logic
├── simulate_realtime.py    # simulates incoming transactions
├── generate_report.py      # builds the summary report + chart
├── data/                   # sample transaction data
├── model.pkl               # trained model (generated)
├── results.csv             # simulation output (generated)
├── spending_chart.png       # category breakdown chart (generated)
└── report.html              # full report (generated)
```

## Why I built this

A hands-on project to practice the full ML workflow end to end: training a model, handling real-time predictions, designing a confidence-based fallback for uncertain cases, and turning raw output into a readable report.
