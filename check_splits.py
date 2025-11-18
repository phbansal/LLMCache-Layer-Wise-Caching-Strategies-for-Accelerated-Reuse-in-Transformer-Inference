# check_splits.py
import pandas as pd

df = pd.read_csv("metadata_preprocessed.csv")

print("Overall label distribution:")
print(df["diagnosis"].value_counts(), "\n")

print("Per-split label distribution:")
print(df.groupby("split")["diagnosis"].value_counts())
