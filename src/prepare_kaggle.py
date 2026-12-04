import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw/kaggle_intrusion/cybersecurity_intrusion_data.csv"
OUT_DIR = "data/processed/kaggle"
TARGET = "attack_detected"

# 1. Load the raw data
df = pd.read_csv(RAW_PATH)
print("Loaded:", df.shape)

# 2. "None" in encryption_used means "no encryption", but pandas reads it as missing
df["encryption_used"] = df["encryption_used"].fillna("None")

# 3. Drop the ID column (it carries no behaviour information)
df = df.drop(columns=["session_id"])

# 4. Convert text columns to 0/1 columns (one-hot encoding)
text_columns = ["protocol_type", "encryption_used", "browser_type"]
df = pd.get_dummies(df, columns=text_columns, dtype=int)

# 5. Safety checks: no missing values, all columns numeric
assert df.isnull().sum().sum() == 0, "There are still missing values!"
assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes), "Non-numeric column found!"

# 6. Split features (X) and label (y), then train/test split
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Save train and test files
os.makedirs(OUT_DIR, exist_ok=True)
train = X_train.copy()
train[TARGET] = y_train
test = X_test.copy()
test[TARGET] = y_test
train.to_csv(f"{OUT_DIR}/train.csv", index=False)
test.to_csv(f"{OUT_DIR}/test.csv", index=False)

# 8. Report
print("Number of feature columns:", X.shape[1])
print("Feature columns:", list(X.columns))
print("Train shape:", train.shape, "| Test shape:", test.shape)
print("Train attack %:", round(y_train.mean() * 100, 2))
print("Test attack %:", round(y_test.mean() * 100, 2))
print("Saved to", OUT_DIR)