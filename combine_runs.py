import pandas as pd
from pathlib import Path

log_files = Path("logs").glob("*.csv")

all_runs = []

for file in log_files:
    df = pd.read_csv(file)
    df["experiment"] = file.stem
    all_runs.append(df)

runs = pd.concat(all_runs, ignore_index=True)

runs.to_csv("runs.csv", index=False)

print("Combined experiments:", runs["experiment"].nunique())
print("Total rows:", len(runs))
print("\nExperiments:")
print(runs["experiment"].unique())
print("\nSaved runs.csv successfully!")