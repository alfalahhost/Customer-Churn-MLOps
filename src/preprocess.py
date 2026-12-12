
import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data/raw/Telco-Customer-Churn.csv"
OUTPUT_PATH = ROOT / "data/processed/pipeline"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(RAW_PATH)

print("Dataset loaded:", df.shape)

# 2. Remove duplicate records
df = df.drop_duplicates()

# 3. Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 4. Handle missing values
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# 5. Remove customer identifier
df = df.drop(columns=["customerID"], errors="ignore")

# 6. Encode target variable
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# 7. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 8. One-hot encode categorical features
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# 9. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. Save processed datasets
X_train.to_csv(OUTPUT_PATH / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_PATH / "X_test.csv", index=False)

y_train.to_csv(OUTPUT_PATH / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_PATH / "y_test.csv", index=False)

# 11. Save feature names
with open(OUTPUT_PATH / "feature_names.json", "w") as f:
    json.dump(X.columns.tolist(), f, indent=4)

# 12. Save preprocessing summary
summary = {
    "total_records": len(df),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "total_features": len(X.columns),
    "churn_distribution": y.value_counts().to_dict()
}

with open(OUTPUT_PATH / "summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nPreprocessing completed successfully!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Training target distribution:")
print(y_train.value_counts())
print("\nOutput directory:", OUTPUT_PATH)
