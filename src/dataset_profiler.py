
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

print("\n======================================")
print("       SYNTHORA AI - DATA PROFILER")
print("======================================")

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("------------------------------")
print("Total Records:", df.shape[0])
print("Total Features:", df.shape[1])
print("Memory Usage (MB):", round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2))

# 2. Numerical feature analysis
print("\n2. NUMERICAL FEATURE ANALYSIS")
print("------------------------------")

numerical_df = df.select_dtypes(include="number")

for column in numerical_df.columns:
    print(f"\nFeature: {column}")
    print("Mean:", round(df[column].mean(), 2))
    print("Median:", round(df[column].median(), 2))
    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())
    print("Standard Deviation:", round(df[column].std(), 2))

# 3. Categorical feature analysis
print("\n3. CATEGORICAL FEATURE ANALYSIS")
print("------------------------------")

categorical_df = df.select_dtypes(include="str")

for column in categorical_df.columns:
    print(f"\nFeature: {column}")
    print("Unique Categories:", df[column].nunique())
    print(df[column].value_counts().head(5))

# 4. Outlier detection using IQR
print("\n4. OUTLIER DETECTION")
print("------------------------------")

for column in numerical_df.columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(f"{column}: {len(outliers)} potential outliers")

# 5. Target distribution
print("\n5. TARGET DISTRIBUTION")
print("------------------------------")

target_counts = df["y"].value_counts()

print(target_counts)
print("\nTarget Percentages:")
print((target_counts / len(df) * 100).round(2))

# 6. Correlation analysis
print("\n6. NUMERICAL FEATURE CORRELATION")
print("------------------------------")

correlation = numerical_df.corr()

print(correlation.round(2))

print("\n======================================")
print("       PROFILING COMPLETED")
print("======================================")
