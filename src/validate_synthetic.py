
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
SYNTHETIC_PATH = BASE_DIR / "data" / "processed" / "synthetic_bank_data.csv"

original_df = pd.read_csv(ORIGINAL_PATH, sep=";")
synthetic_df = pd.read_csv(SYNTHETIC_PATH)

print("\n======================================")
print(" SYNTHORA AI - SYNTHETIC VALIDATION")
print("======================================")

print("\n1. DATASET SIZE")
print("------------------------------")
print("Original records:", len(original_df))
print("Synthetic records:", len(synthetic_df))

print("\n2. FEATURE VALIDATION")
print("------------------------------")
print("Original features:", len(original_df.columns))
print("Synthetic features:", len(synthetic_df.columns))
print("Same feature names:", list(original_df.columns) == list(synthetic_df.columns))

print("\n3. MISSING VALUE CHECK")
print("------------------------------")
print("Synthetic missing values:", synthetic_df.isnull().sum().sum())

print("\n4. DUPLICATE CHECK")
print("------------------------------")
print("Synthetic duplicate rows:", synthetic_df.duplicated().sum())

print("\n5. SYNTHETIC DATA PREVIEW")
print("------------------------------")
print(synthetic_df.head())

print("\n======================================")
print(" VALIDATION COMPLETED")
print("======================================")
