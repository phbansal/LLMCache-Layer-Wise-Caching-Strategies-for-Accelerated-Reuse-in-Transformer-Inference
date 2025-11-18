# build_metadata_from_oasis.py
import os
import re
import glob
import pandas as pd

# 1) CHANGE THIS to the folder where your 436 .nii files live
NII_FOLDER = r"C:\Users\saibi\OneDrive\Desktop\alzheimers-clinpatch\oasis\OASIS"

# 2) CSV from OASIS / Kaggle
CSV_PATH = "oasis_cross-sectional.csv"

# Load clinical data
df = pd.read_csv(CSV_PATH)

# Standardize column names (depends on the exact file, but these are common)
# We expect columns: ID, M/F, Age, MMSE, CDR
if "ID" not in df.columns:
    raise ValueError("Expected an 'ID' column in oasis_cross-sectional.csv")

# Make a lookup: MRI ID -> row
df_indexed = df.set_index("ID")

rows = []

nii_files = glob.glob(os.path.join(NII_FOLDER, "*.nii")) + \
            glob.glob(os.path.join(NII_FOLDER, "*.nii.gz"))

print(f"Found {len(nii_files)} NIfTI files.")

pattern = re.compile(r"(OAS1_\d{4}_MR\d)")  # e.g. OAS1_0001_MR1

for fpath in nii_files:
    fname = os.path.basename(fpath)
    match = pattern.search(fname)
    if not match:
        print(f"WARNING: could not find OAS1_xxxx_MR? pattern in filename: {fname}")
        continue

    mri_id = match.group(1)  # e.g. 'OAS1_0001_MR1'

    if mri_id not in df_indexed.index:
        print(f"WARNING: MRI ID {mri_id} not found in CSV; skipping.")
        continue

    row = df_indexed.loc[mri_id]

    # Extract fields (be careful with exact column names)
    sex = row.get("M/F", None)
    age = row.get("Age", None)
    mmse = row.get("MMSE", None)
    cdr = row.get("CDR", None)

    # Binary label using CDR
    if pd.isna(cdr):
        print(f"WARNING: CDR missing for {mri_id}, skipping.")
        continue

    diagnosis = "CN" if float(cdr) == 0.0 else "AD"

    rows.append({
        "subject_id": mri_id,
        "raw_nii_path": fpath,
        "diagnosis": diagnosis,
        "age": age,
        "sex": sex,
        "mmse": mmse
    })

meta_df = pd.DataFrame(rows)
meta_df.to_csv("metadata_raw.csv", index=False)
print(f"Saved metadata_raw.csv with {len(meta_df)} rows.")
