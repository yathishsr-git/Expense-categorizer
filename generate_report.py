"""
generate_report.py
---------------------
STEP 3 of the project.

What this file does (in plain English):
- Reads results.csv (created by simulate_realtime.py)
- Calculates total spending per category
- Draws a pie chart (spending_chart.png) so you can SEE where the money went
- Builds a simple report.html file you can open in any browser -- this is
  what you show off in your resume/portfolio demo (screenshot it or share
  the file).

How to run (after simulate_realtime.py has been run at least once):
    python3 generate_report.py
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")

# 1. Total spend per category
summary = df.groupby("final_category")["amount"].sum().sort_values(ascending=False)

print("=" * 50)
print(" SPENDING SUMMARY BY CATEGORY")
print("=" * 50)
for category, total in summary.items():
    print(f"  {category:<15} Rs. {total:,.0f}")
print(f"\n  TOTAL SPEND:      Rs. {df['amount'].sum():,.0f}")

# 2. How much the model got right vs needed correction
total_txns = len(df)
corrected = df["was_corrected_by_user"].sum()
auto_accuracy = 100 * (total_txns - corrected) / total_txns
print(f"\n  Transactions the model categorized correctly on its own: "
      f"{total_txns - corrected}/{total_txns} ({auto_accuracy:.1f}%)")

# 3. Pie chart
plt.figure(figsize=(7, 7))
plt.pie(summary.values, labels=summary.index, autopct="%1.1f%%", startangle=140)
plt.title("Spending by Category")
plt.tight_layout()
plt.savefig("spending_chart.png")
print("\n  Chart saved as spending_chart.png")

# 4. Simple HTML report
rows_html = "".join(
    f"<tr><td>{r.description}</td><td>Rs. {r.amount}</td>"
    f"<td>{r.final_category}</td><td>{r.confidence}%</td>"
    f"<td>{'Yes' if r.was_corrected_by_user else 'No'}</td></tr>"
    for r in df.itertuples()
)

html = f"""
<html>
<head>
<title>Expense Categorizer Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; background:#f7f7fb; color:#222; }}
  h1 {{ color:#3a3a8c; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 20px; background:white; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
  th {{ background-color: #3a3a8c; color: white; }}
  tr:nth-child(even) {{ background-color: #f2f2f9; }}
  img {{ margin-top: 20px; max-width: 500px; }}
  .total {{ font-size: 20px; font-weight: bold; margin-top: 15px; }}
</style>
</head>
<body>
  <h1>Real-Time Expense Categorizer -- Report</h1>
  <p>Total transactions processed: {total_txns}</p>
  <p>Model auto-categorization accuracy (no human correction needed): {auto_accuracy:.1f}%</p>
  <div class="total">Total Spend: Rs. {df['amount'].sum():,.0f}</div>
  <img src="spending_chart.png" alt="Spending by category chart">
  <h2>Transaction Log</h2>
  <table>
    <tr><th>Description</th><th>Amount</th><th>Category</th><th>Confidence</th><th>Corrected by user?</th></tr>
    {rows_html}
  </table>
</body>
</html>
"""

with open("report.html", "w") as f:
    f.write(html)

print("  Full report saved as report.html -- open it in your browser.")
