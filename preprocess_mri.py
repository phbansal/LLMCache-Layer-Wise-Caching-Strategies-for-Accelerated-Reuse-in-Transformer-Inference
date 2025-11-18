# preprocess_mri.py
import os
import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm

TARGET_SHAPE = (96, 128, 128)

def load_and_resample(nii_path, target_shape=TARGET_SHAPE):
    img = nib.load(nii_path)
    data = img.get_fdata().astype(np.float32)

    # Simple center crop or pad to target shape
    # For serious work, use proper resampling, skull stripping, registration.
    z, y, x = data.shape
    tz, ty, tx = target_shape

    # Resize with basic interpolation (nearest), or use scipy.ndimage.zoom
    zoom_factors = (tz / z, ty / y, tx / x)

    from scipy.ndimage import zoom
    data_resized = zoom(data, zoom_factors, order=1)

    # Z-score normalize
    m = data_resized.mean()
    s = data_resized.std() + 1e-6
    data_resized = (data_resized - m) / s

    # Add channel dim
    data_resized = np.expand_dims(data_resized, axis=0)  # (1, Z, Y, X)
    return data_resized

def main():
    meta_path = "metadata_raw.csv"   # input CSV
    out_root = "preprocessed_volumes"
    os.makedirs(out_root, exist_ok=True)

    df = pd.read_csv(meta_path)

    out_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        sid = row["subject_id"]
        nii_path = row["raw_nii_path"]
        diagnosis = row["diagnosis"]
        age = row.get("age", None)
        sex = row.get("sex", None)
        mmse = row.get("mmse", None)

        vol = load_and_resample(nii_path)
        out_path = os.path.join(out_root, f"{sid}.npy")
        np.save(out_path, vol)

        out_rows.append({
            "subject_id": sid,
            "volume_path": out_path,
            "diagnosis": diagnosis,
            "age": age,
            "sex": sex,
            "mmse": mmse
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv("metadata_preprocessed.csv", index=False)
    print("Saved metadata_preprocessed.csv and .npy volumes.")

if __name__ == "__main__":
    main()
