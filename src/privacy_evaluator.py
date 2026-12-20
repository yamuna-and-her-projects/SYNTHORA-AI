import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
ORIGINAL_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
SYNTHETIC_PATH = BASE_DIR / "data" / "processed" / "synthetic_bank_data.csv"

# Reports directory
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
original_df = pd.read_csv(ORIGINAL_PATH, sep=";")

# Load synthetic dataset
synthetic_df = pd.read_csv(SYNTHETIC_PATH)

print("\n======================================")
print(" SYNTHORA AI - PRIVACY RISK EVALUATION")
print("======================================")

print("\nOriginal dataset shape:", original_df.shape)
print("Synthetic dataset shape:", synthetic_df.shape)

# Select numerical features
numerical_columns = original_df.select_dtypes(
    include="number"
).columns.tolist()

print("\nNumerical features selected:")
print(numerical_columns)

# Prepare numerical data
original_numeric = original_df[numerical_columns].copy()
synthetic_numeric = synthetic_df[numerical_columns].copy()

print("\nNumerical datasets prepared successfully!")
print("Original numerical shape:", original_numeric.shape)
print("Synthetic numerical shape:", synthetic_numeric.shape)

# Standardize numerical features
scaler = StandardScaler()

original_scaled = scaler.fit_transform(original_numeric)
synthetic_scaled = scaler.transform(synthetic_numeric)

print("\nNumerical features standardized successfully!")

# Build nearest neighbour model
nn_model = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
)

# Learn the original dataset
nn_model.fit(original_scaled)

# Find nearest original records for synthetic data
synthetic_distances, synthetic_indices = nn_model.kneighbors(
    synthetic_scaled,
    n_neighbors=1
)

# Find nearest other original records
original_distances, original_indices = nn_model.kneighbors(
    original_scaled,
    n_neighbors=2
)

# Exclude each original record's distance to itself
original_nn_distances = original_distances[:, 1]

# Extract synthetic nearest distances
synthetic_nn_distances = synthetic_distances[:, 0]

print("\nNearest neighbour distances calculated successfully!")

# Calculate distance statistics
original_mean_distance = np.mean(original_nn_distances)
synthetic_mean_distance = np.mean(synthetic_nn_distances)

original_median_distance = np.median(original_nn_distances)
synthetic_median_distance = np.median(synthetic_nn_distances)

print("\n======================================")
print(" PRIVACY DISTANCE STATISTICS")
print("======================================")

print("\nOriginal nearest neighbour mean:",
      round(original_mean_distance, 4))

print("Synthetic nearest neighbour mean:",
      round(synthetic_mean_distance, 4))

print("\nOriginal nearest neighbour median:",
      round(original_median_distance, 4))

print("Synthetic nearest neighbour median:",
      round(synthetic_median_distance, 4))

# Identify unusually close synthetic records
threshold = np.percentile(original_nn_distances, 5)

high_risk_records = synthetic_nn_distances < threshold

high_risk_count = np.sum(high_risk_records)

high_risk_percentage = (
    high_risk_count / len(synthetic_nn_distances)
) * 100

print("\n======================================")
print(" CLOSE RECORD RISK ANALYSIS")
print("======================================")

print("\nDistance threshold:", round(threshold, 4))
print("Potentially high-risk records:", high_risk_count)
print("Potential risk percentage:",
      round(high_risk_percentage, 2), "%")

# Create privacy evaluation report
privacy_report = pd.DataFrame({
    "Metric": [
        "Original Mean Distance",
        "Synthetic Mean Distance",
        "Original Median Distance",
        "Synthetic Median Distance",
        "Distance Threshold",
        "Potentially High-Risk Records",
        "Potential Risk Percentage"
    ],
    "Value": [
        original_mean_distance,
        synthetic_mean_distance,
        original_median_distance,
        synthetic_median_distance,
        threshold,
        high_risk_count,
        high_risk_percentage
    ]
})

# Save report
report_path = REPORTS_DIR / "privacy_report.csv"
privacy_report.to_csv(report_path, index=False)

print("\nPrivacy report saved successfully!")
print("Report location:", report_path)