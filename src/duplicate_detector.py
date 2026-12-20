
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
ORIGINAL_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
SYNTHETIC_PATH = BASE_DIR / "data" / "processed" / "synthetic_bank_data.csv"

# Reports directory
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
original_df = pd.read_csv(ORIGINAL_PATH, sep=";")
synthetic_df = pd.read_csv(SYNTHETIC_PATH)

print("\n======================================")
print(" SYNTHORA AI - DUPLICATE DETECTION")
print("======================================")

print("\nOriginal dataset shape:", original_df.shape)
print("Synthetic dataset shape:", synthetic_df.shape)

# Check duplicate records within each dataset
original_duplicates = original_df.duplicated().sum()
synthetic_duplicates = synthetic_df.duplicated().sum()

# Check exact matches between original and synthetic datasets
original_records = set(
    original_df.astype(str).itertuples(index=False, name=None)
)

synthetic_records = [
    tuple(row)
    for row in synthetic_df.astype(str).itertuples(
        index=False, name=None
    )
]

matching_records = [
    record for record in synthetic_records
    if record in original_records
]

matching_count = len(matching_records)

matching_percentage = (
    matching_count / len(synthetic_df)
) * 100

# Display results
print("\n======================================")
print(" DUPLICATE DETECTION RESULTS")
print("======================================")

print("\nDuplicates within original dataset:",
      original_duplicates)

print("Duplicates within synthetic dataset:",
      synthetic_duplicates)

print("\nExact original-synthetic matches:",
      matching_count)

print("Exact match percentage:",
      round(matching_percentage, 2), "%")

# Create report
duplicate_report = pd.DataFrame({
    "Metric": [
        "Original Internal Duplicates",
        "Synthetic Internal Duplicates",
        "Exact Original-Synthetic Matches",
        "Exact Match Percentage"
    ],
    "Value": [
        original_duplicates,
        synthetic_duplicates,
        matching_count,
        matching_percentage
    ]
})

# Save report
report_path = REPORTS_DIR / "duplicate_report.csv"
duplicate_report.to_csv(report_path, index=False)

print("\nDuplicate report saved successfully!")
print("Report location:", report_path)
