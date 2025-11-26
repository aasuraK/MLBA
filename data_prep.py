# --------------------------------------------
# File: data_prep.py
# --------------------------------------------
import os
import pandas as pd
import numpy as np

# Input folders
REAL_DIR = "income_statements/real"
FRAUD_DIR = "income_statements/fraud"

OUTPUT_PATH = "output/features_dataset.csv"
os.makedirs("output", exist_ok=True)

def load_and_label_files():
    data = []
    labels = []

    # Load real
    for file in os.listdir(REAL_DIR):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(REAL_DIR, file))
            df["__label__"] = 0
            data.append(df)
    
    # Load fraud
    for file in os.listdir(FRAUD_DIR):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(FRAUD_DIR, file))
            # Drop metadata columns if present
            drop_cols = ["companyName", "fraudType", "fraudGeneratedAt"]
            df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
            df["__label__"] = 1
            data.append(df)

    full = pd.concat(data, ignore_index=True)

    # Drop index/unnamed columns
    full = full.loc[:, ~full.columns.str.contains("^Unnamed")]

    # Keep only numeric columns
    num_df = full.select_dtypes(include=[np.number])
    
    # Fill missing values with 0
    num_df = num_df.fillna(0)

    return num_df

if __name__ == "__main__":
    dataset = load_and_label_files()
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Features dataset saved to {OUTPUT_PATH} with shape {dataset.shape}")
