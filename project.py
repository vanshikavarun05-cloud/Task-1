from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Resolve files relative to this script.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Load and inspect the dataset.
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}. Keep dataset.csv inside the data folder."
    )

df = pd.read_csv(DATA_FILE)
print("First five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset information:")
df.info()
print("\nMissing values by column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# 2. Data cleaning.
# The supplied dataset has no missing values or exact duplicate rows.
# The checks remain in place so the workflow can be reused on updated data.
df_clean = df.copy()
missing_before = int(df_clean.isnull().sum().sum())
duplicates_before = int(df_clean.duplicated().sum())

if missing_before:
    numeric_cols = df_clean.select_dtypes(include="number").columns
    categorical_cols = df_clean.select_dtypes(exclude="number").columns
    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    for col in categorical_cols:
        if df_clean[col].isnull().any():
            mode = df_clean[col].mode()
            if not mode.empty:
                df_clean[col] = df_clean[col].fillna(mode.iloc[0])

if duplicates_before:
    df_clean = df_clean.drop_duplicates()

print("\nCleaning summary:")
print("Missing values before cleaning:", missing_before)
print("Duplicate rows before cleaning:", duplicates_before)
print("Rows after cleaning:", len(df_clean))

# 3. Outlier detection using the IQR rule.
score_columns = ["math score", "reading score", "writing score"]
outlier_rows = []
for col in score_columns:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((df_clean[col] < lower) | (df_clean[col] > upper)).sum())
    outlier_rows.append({
        "Feature": col,
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outlier Count": count
    })

outlier_summary = pd.DataFrame(outlier_rows)
print("\nIQR outlier summary:")
print(outlier_summary.to_string(index=False))
outlier_summary.to_csv(OUTPUT_DIR / "outlier_summary.csv", index=False)

# 4. Correlation heatmap of the three score variables.
correlation = df_clean[score_columns].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", vmin=0, vmax=1)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 5. Score distributions.
axes = df_clean[score_columns].hist(figsize=(10, 6), bins=10, edgecolor="black")
plt.suptitle("Score Distributions")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "score_distributions.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 6. Gender distribution.
plt.figure(figsize=(6, 4))
sns.countplot(data=df_clean, x="gender", color="steelblue")
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gender_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 7. Mathematics vs reading score, separated by gender.
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df_clean,
    x="math score",
    y="reading score",
    hue="gender",
    alpha=0.8
)
plt.title("Math Score vs Reading Score")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "math_vs_reading.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 8. Boxplots for score comparison and potential outliers.
plt.figure(figsize=(8, 5))
sns.boxplot(data=df_clean[score_columns])
plt.title("Score Boxplot")
plt.xlabel("Score Type")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "score_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 9. Save descriptive statistics and a concise project summary.
df_clean[score_columns].describe().to_csv(OUTPUT_DIR / "score_statistics.csv")
summary = (
    "Data Cleaning & Visualization – Student Performance Dataset\n"
    f"Rows: {len(df_clean)}\n"
    f"Columns: {len(df_clean.columns)}\n"
    f"Missing values before cleaning: {missing_before}\n"
    f"Duplicate rows before cleaning: {duplicates_before}\n"
    f"Math-reading correlation: {correlation.loc['math score', 'reading score']:.3f}\n"
    f"Math-writing correlation: {correlation.loc['math score', 'writing score']:.3f}\n"
    f"Reading-writing correlation: {correlation.loc['reading score', 'writing score']:.3f}\n"
)
(OUTPUT_DIR / "analysis_summary.txt").write_text(summary, encoding="utf-8")

print(f"\nAnalysis completed. Files saved in: {OUTPUT_DIR.resolve()}")
