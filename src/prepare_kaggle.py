import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_PATH = "data/raw/kaggle_intrusion/cybersecurity_intrusion_data.csv"
OUT_DIR = "data/processed/kaggle"
TARGET = "attack_detected"
IDENTIFIER = "session_id"
CATEGORICAL_COLUMNS = ["protocol_type", "encryption_used", "browser_type"]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def report_split(name, labels):
    counts = labels.value_counts().reindex([0, 1], fill_value=0)
    percentages = labels.value_counts(normalize=True).reindex([0, 1], fill_value=0) * 100
    print(f"{name} class counts (0=Normal, 1=Attack):")
    for label in (0, 1):
        print(f"  {label}: {counts[label]} ({percentages[label]:.2f}%)")


def main():
    df = pd.read_csv(RAW_PATH)
    print("Loaded:", df.shape)

    required_columns = {TARGET, IDENTIFIER, *CATEGORICAL_COLUMNS}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df["encryption_used"] = df["encryption_used"].fillna("None")
    if df[TARGET].isna().any() or not df[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must contain only non-missing values 0 and 1.")

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, IDENTIFIER])
    if X.isna().any().any():
        missing = X.isna().sum()
        raise ValueError(f"Unexpected missing feature values:\n{missing[missing > 0]}")

    numeric_columns = [
        column for column in X.columns if column not in CATEGORICAL_COLUMNS
    ]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    scaler.fit(X_train[numeric_columns])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(X_train[CATEGORICAL_COLUMNS])

    encoded_columns = encoder.get_feature_names_out(CATEGORICAL_COLUMNS).tolist()
    feature_columns = numeric_columns + encoded_columns

    def transform(features):
        numeric = pd.DataFrame(
            scaler.transform(features[numeric_columns]),
            columns=numeric_columns,
            index=features.index,
        )
        categorical = pd.DataFrame(
            encoder.transform(features[CATEGORICAL_COLUMNS]),
            columns=encoded_columns,
            index=features.index,
        )
        return pd.concat([numeric, categorical], axis=1)[feature_columns]

    train = transform(X_train)
    train[TARGET] = y_train
    test = transform(X_test)
    test[TARGET] = y_test

    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    print("Feature columns:", feature_columns)
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    report_split("Train", y_train)
    report_split("Test", y_test)
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
