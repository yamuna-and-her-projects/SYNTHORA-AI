
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Reports directory
REPORTS_DIR = BASE_DIR / "reports"

# Input report paths
PRIVACY_PATH = REPORTS_DIR / "privacy_report.csv"
DUPLICATE_PATH = REPORTS_DIR / "duplicate_report.csv"
NUMERICAL_PATH = REPORTS_DIR / "numerical_similarity.csv"
CATEGORICAL_PATH = REPORTS_DIR / "categorical_similarity.csv"

# Output report path
SUMMARY_PATH = REPORTS_DIR / "unified_privacy_report.csv"


def load_report(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    return pd.read_csv(path)


print("\n======================================")
print(" SYNTHORA AI - UNIFIED PRIVACY ASSESSMENT")
print("======================================")

# Load reports
privacy_df = load_report(PRIVACY_PATH)
duplicate_df = load_report(DUPLICATE_PATH)
numerical_df = load_report(NUMERICAL_PATH)
categorical_df = load_report(CATEGORICAL_PATH)

# Convert report metrics into a dictionary
privacy_metrics = dict(
    zip(privacy_df["Metric"], privacy_df["Value"])
)

duplicate_metrics = dict(
    zip(duplicate_df["Metric"], duplicate_df["Value"])
)

# Calculate average similarity
numerical_similarity = pd.to_numeric(
    numerical_df["Similarity (%)"], errors="coerce"
).mean()

categorical_similarity = pd.to_numeric(
    categorical_df["Similarity (%)"], errors="coerce"
).mean()

# Extract privacy metrics
high_risk_count = privacy_metrics[
    "Potentially High-Risk Records"
]

high_risk_percentage = privacy_metrics[
    "Potential Risk Percentage"
]

exact_matches = duplicate_metrics[
    "Exact Original-Synthetic Matches"
]

exact_match_percentage = duplicate_metrics[
    "Exact Match Percentage"
]

# Build unified assessment
summary = pd.DataFrame({
    "Assessment": [
        "Average Numerical Similarity (%)",
        "Average Categorical Similarity (%)",
        "Potentially High-Risk Records",
        "Potential Risk Percentage (%)",
        "Exact Original-Synthetic Matches",
        "Exact Match Percentage (%)"
    ],
    "Result": [
        numerical_similarity,
        categorical_similarity,
        high_risk_count,
        high_risk_percentage,
        exact_matches,
        exact_match_percentage
    ]
})

# Save report
summary.to_csv(SUMMARY_PATH, index=False)

# Display results
print("\nUNIFIED ASSESSMENT RESULTS")
print("--------------------------------------")

for _, row in summary.iterrows():
    print(
        f"{row['Assessment']}: "
        f"{row['Result']:.2f}"
    )

print("\nUnified privacy report saved successfully!")
print("Report location:", SUMMARY_PATH)

print("\nNote: These are screening metrics,")
print("not a formal privacy guarantee.")
