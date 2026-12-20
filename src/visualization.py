
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "bank-full.csv"

# Report output folder
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Visualization style
sns.set_theme(style="whitegrid")

print("\n======================================")
print("  SYNTHORA AI - VISUALIZATION ENGINE")
print("======================================")

# 1. Age Distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "age_distribution.png")
plt.close()

# 2. Balance Distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="balance", bins=50, kde=True)
plt.title("Customer Account Balance Distribution")
plt.xlabel("Balance")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "balance_distribution.png")
plt.close()

# 3. Job Category Distribution
plt.figure(figsize=(10, 6))
job_order = df["job"].value_counts().index
sns.countplot(data=df, y="job", order=job_order)
plt.title("Customer Distribution by Job")
plt.xlabel("Number of Customers")
plt.ylabel("Job Category")
plt.tight_layout()
plt.savefig(REPORT_DIR / "job_distribution.png")
plt.close()

# 4. Subscription Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y", order=["no", "yes"])
plt.title("Term Deposit Subscription Distribution")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "subscription_distribution.png")
plt.close()

# 5. Correlation Heatmap
numerical_df = df.select_dtypes(include="number")
correlation = numerical_df.corr()

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png")
plt.close()

print("\nVisualizations generated successfully!")

print("\nSaved Files:")
for file in REPORT_DIR.glob("*.png"):
    print(file.name)

print("\n======================================")
print("  VISUALIZATION COMPLETED")
print("======================================")
