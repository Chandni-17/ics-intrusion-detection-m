"""Combine all results/*_results.json into one table and one chart.

Run from the repo root (after every dataset's results file exists):
    python src/compare.py
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")           # lets it run without a window
import matplotlib.pyplot as plt
import pandas as pd

rows = []
for f in sorted(glob.glob("results/*_results.json")):
    rows += json.load(open(f))
if not rows:
    raise SystemExit("No results/*_results.json files found yet.")

df = pd.DataFrame(rows)
cols = ["dataset", "model", "accuracy", "precision", "recall", "f1"]
table = df[cols].round(4).sort_values(["dataset", "model"])
table.to_csv("results/comparison_table.csv", index=False)
print(table.to_string(index=False))

# chart: F1 per dataset, one bar per model
pivot = df.pivot(index="dataset", columns="model", values="f1")
pivot.plot(kind="bar", figsize=(8, 5))
plt.ylabel("F1-score")
plt.title("Decision Tree vs SVM across datasets")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/comparison_chart.png", dpi=200)
print("\nSaved results/comparison_table.csv and results/comparison_chart.png")
