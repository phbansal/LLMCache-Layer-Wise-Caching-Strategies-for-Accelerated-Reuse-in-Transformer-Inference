# create_splits.py
import pandas as pd
from sklearn.model_selection import train_test_split

meta_path = "metadata_preprocessed.csv"

df = pd.read_csv(meta_path)

# Example: stratify by diagnosis
train_val, test = train_test_split(
    df,
    test_size=0.2,
    stratify=df["diagnosis"],
    random_state=42
)

train, val = train_test_split(
    train_val,
    test_size=0.25,  # 0.25 of 0.8 = 0.2 of total
    stratify=train_val["diagnosis"],
    random_state=42
)

train["split"] = "train"
val["split"] = "val"
test["split"] = "test"

df_split = pd.concat([train, val, test], ignore_index=True)
df_split.to_csv("metadata_preprocessed.csv", index=False)

print(df_split["split"].value_counts())
