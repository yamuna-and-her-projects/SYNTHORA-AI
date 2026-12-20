
import pandas as pd
from pathlib import Path
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print(" SYNTHORA AI - SYNTHETIC GENERATOR")
print("======================================")

# 1. Load original dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Preserve the special meaning of pdays = -1
df["pdays_not_contacted"] = df["pdays"] == -1

# Use 0 as a temporary value instead of NaN
df.loc[df["pdays"] == -1, "pdays"] = 0

print("\nOriginal dataset loaded:", df.shape)

# 2. Detect dataset metadata
metadata = Metadata.detect_from_dataframes(
    data={"bank": df}
)


# 3. Create synthesizer
synthesizer = GaussianCopulaSynthesizer(metadata)

# 4. Train synthesizer
print("\nTraining synthetic data model...")
synthesizer.fit(data={"bank": df})

print("Model training completed!")

# 5. Generate 1,000 synthetic records
print("\nGenerating synthetic records...")

synthetic_data = synthesizer.sample(num_rows=1000)
synthetic_data = synthetic_data["bank"]

# Restore the special pdays value
synthetic_data.loc[
    synthetic_data["pdays_not_contacted"] == True,
    "pdays"
] = -1

# Correct invalid zero values
synthetic_data.loc[
    synthetic_data["pdays"] == 0,
    "pdays"
] = 1

# Remove the temporary helper feature
synthetic_data = synthetic_data.drop(
    columns=["pdays_not_contacted"]
)

# 6. Save synthetic dataset
output_path = OUTPUT_DIR / "synthetic_bank_data.csv"
synthetic_data.to_csv(output_path, index=False)

print("\nSynthetic data generated successfully!")
print("Generated records:", len(synthetic_data))
print("Generated features:", len(synthetic_data.columns))
print("Saved location:", output_path)

print("\n======================================")
print(" SYNTHETIC GENERATION COMPLETED")
print("======================================")
