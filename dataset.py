# dataset.py
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_MAP = {
    "CN": 0,
    "AD": 1
}

def encode_sex(sex_str):
    # Adjust as needed
    if isinstance(sex_str, str):
        return 1.0 if sex_str.upper().startswith("M") else 0.0
    return 0.0

class MRIDataset(Dataset):
    def __init__(self, meta_csv, split="train"):
        """
        meta_csv should have:
        subject_id, volume_path, diagnosis, age, sex, mmse, split
        """
        df = pd.read_csv(meta_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        vol_path = row["volume_path"]
        diagnosis = row["diagnosis"]

        vol = np.load(vol_path).astype("float32")  # (1, Z, Y, X)

        label = LABEL_MAP[diagnosis]
        age = row.get("age", None)
        sex = row.get("sex", None)
        mmse = row.get("mmse", None)

        # Build clinical feature vector [age, sex, mmse]
        age_val = float(age) if pd.notna(age) else 0.0
        sex_val = encode_sex(sex)
        mmse_val = float(mmse) if pd.notna(mmse) else 0.0

        clinical = np.array([age_val, sex_val, mmse_val], dtype="float32")

        vol_t = torch.from_numpy(vol)           # (1, Z, Y, X)
        clinical_t = torch.from_numpy(clinical) # (3,)
        label_t = torch.tensor(label, dtype=torch.long)
        mmse_t = torch.tensor(mmse_val, dtype=torch.float32)

        return vol_t, clinical_t, label_t, mmse_t
