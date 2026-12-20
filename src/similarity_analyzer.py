
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
SYNTHETIC_PATH = BASE_DIR / "data" / "processed" / "synthetic_bank_data.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

original_df = pd.read_csv(ORIGINAL_PATH, sep=";")
synthetic_df = pd.read_csv(SYNTHETIC_PATH)

print("\nPDAYS MISSING VALUE CHECK")

print(
    "Original missing values:",
    original_df["pdays"].isna().sum()
)

print(
    "Synthetic missing values:",
    synthetic_df["pdays"].isna().sum()
)

print("\nSynthetic pdays summary:")
print(synthetic_df["pdays"].describe())

print("\n======================================")
print(" PDAYS FEATURE INVESTIGATION")
print("======================================")

print("\nOriginal pdays distribution:")
print(original_df["pdays"].value_counts().head(10))

print("\nSynthetic pdays distribution:")
print(synthetic_df["pdays"].value_counts().head(10))

print("\nPercentage of -1 values:")

print(
    "Original:",
    round((original_df["pdays"] == -1).mean() * 100, 2),
    "%"
)

print(
    "Synthetic:",
    round((synthetic_df["pdays"] == -1).mean() * 100, 2),
    "%"
)

print("\n======================================")
print(" SYNTHORA AI - SIMILARITY INTELLIGENCE")
print("======================================")

# 1. Compare numerical features
numerical_columns = original_df.select_dtypes(
    include="number"
).columns

numerical_results = []

print("\n1. NUMERICAL FEATURE SIMILARITY")
print("--------------------------------------")

for column in numerical_columns:
    result = ks_2samp(
        original_df[column],
        synthetic_df[column]
    )

    similarity = (1 - result.statistic) * 100

    numerical_results.append({
        "Feature": column,
        "KS Statistic": round(result.statistic, 4),
        "Similarity (%)": round(similarity, 2)
    })

    print(f"\nFeature: {column}")
    print("KS Statistic:", round(result.statistic, 4))
    print("Distribution Similarity (%):", round(similarity, 2))

# 2. Compare categorical features
categorical_columns = [
    column for column in original_df.columns
    if column not in numerical_columns
]

categorical_results = []

print("\n2. CATEGORICAL FEATURE SIMILARITY")
print("--------------------------------------")

for column in categorical_columns:
    original_distribution = original_df[column].value_counts(
        normalize=True
    )

    synthetic_distribution = synthetic_df[column].value_counts(
        normalize=True
    )

    all_categories = original_distribution.index.union(
        synthetic_distribution.index
    )

    original_distribution = original_distribution.reindex(
        all_categories, fill_value=0
    )

    synthetic_distribution = synthetic_distribution.reindex(
        all_categories, fill_value=0
    )

    tvd = 0.5 * abs(
        original_distribution - synthetic_distribution
    ).sum()

    similarity = (1 - tvd) * 100

    categorical_results.append({
        "Feature": column,
        "Total Variation Distance": round(tvd, 4),
        "Similarity (%)": round(similarity, 2)
    })

    print(f"\nFeature: {column}")
    print("Total Variation Distance:", round(tvd, 4))
    print("Distribution Similarity (%):", round(similarity, 2))

# 3. Save reports
numerical_report = pd.DataFrame(numerical_results)
categorical_report = pd.DataFrame(categorical_results)

numerical_report.to_csv(
    REPORT_DIR / "numerical_similarity.csv",
    index=False
)

categorical_report.to_csv(
    REPORT_DIR / "categorical_similarity.csv",
    index=False
)

print("\n======================================")
print(" SIMILARITY ANALYSIS COMPLETED")
print("======================================")
print("Reports saved in:", REPORT_DIR)
