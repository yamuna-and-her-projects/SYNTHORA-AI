
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset location
DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Display basic information
print("\n========== SYNTHORA AI ==========")
print("SMART DATASET ANALYZER")
print("================================")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. First 5 Rows:")
print(df.head())

print("\n3. Column Names:")
print(df.columns.tolist())

print("\n4. Data Types:")
print(df.dtypes)

print("\n5. Missing Values:")
print(df.isnull().sum())

print("\n6. Duplicate Rows:")
print(df.duplicated().sum())

print("\n7. Numerical Columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\n8. Categorical Columns:")
print(df.select_dtypes(include="str").columns.tolist())

print("\n9. Statistical Summary:")
print(df.describe(include="all"))

print("\n========== ANALYSIS COMPLETE ==========")
