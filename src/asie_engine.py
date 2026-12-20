
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"

df = pd.read_csv(DATA_PATH, sep=";")

print("\n======================================")
print("   SYNTHORA AI - ASIE ENGINE")
print("======================================")

# 1. Dataset Analysis
total_records = df.shape[0]
total_features = df.shape[1]

numerical_features = df.select_dtypes(include="number").columns.tolist()
categorical_features = df.select_dtypes(include="str").columns.tolist()

missing_values = df.isnull().sum().sum()

categorical_ratio = len(categorical_features) / total_features

# 2. Display Dataset Characteristics
print("\n1. DATASET CHARACTERISTICS")
print("------------------------------")
print("Total Records:", total_records)
print("Total Features:", total_features)
print("Numerical Features:", len(numerical_features))
print("Categorical Features:", len(categorical_features))
print("Missing Values:", missing_values)

# 3. Adaptive Technique Selection
print("\n2. ASIE DECISION ANALYSIS")
print("------------------------------")

if total_records < 1000:
    selected_method = "Gaussian Copula"
    reason = "Small dataset size. Start with a simpler statistical approach."

elif categorical_ratio >= 0.5 and total_records >= 5000:
    selected_method = "CTGAN"
    reason = "Large dataset with a high proportion of categorical features."

else:
    selected_method = "Gaussian Copula"
    reason = "A statistical baseline is a suitable starting point."

# 4. Display Recommendation
print("\n3. GENERATION TECHNIQUE RECOMMENDATION")
print("------------------------------")
print("Selected Technique:", selected_method)
print("Reason:", reason)

print("\n======================================")
print("   ASIE ANALYSIS COMPLETED")
print("======================================")
