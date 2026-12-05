import itertools
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

EVENTS_PATH = "data/raw/hdfs_v1/Event_occurrence_matrix.csv"
LABELS_PATH = "data/raw/hdfs_v1/anomaly_label.csv"
OUT_DIR = "data/processed/hdfs"
TARGET = "Label"
TEST_SIZE = 0.2
RANDOM_STATE = 42
CHUNK_SIZE = 50000
LABEL_MAPPING = {"Normal": 0, "Anomaly": 1}
EVENT_LABEL_MAPPING = {"Success": 0, "Fail": 1}
FEATURE_COLUMNS = [f"E{i}" for i in range(1, 30)]


def read_feature_chunks():
    return pd.read_csv(
        EVENTS_PATH,
        usecols=FEATURE_COLUMNS,
        chunksize=CHUNK_SIZE,
    )


def report_split(name, labels):
    counts = pd.Series(labels).value_counts().reindex([0, 1], fill_value=0)
    total = len(labels)
    print(f"{name} class counts (0=Normal, 1=Anomaly):")
    for label in (0, 1):
        percentage = counts[label] / total * 100 if total else 0
        print(f"  {label}: {counts[label]} ({percentage:.2f}%)")


def load_and_validate_targets():
    targets = []
    row_count = 0
    event_chunks = pd.read_csv(
        EVENTS_PATH,
        usecols=["BlockId", "Label"],
        dtype={"BlockId": str},
        chunksize=CHUNK_SIZE,
    )
    label_chunks = pd.read_csv(
        LABELS_PATH,
        usecols=["BlockId", TARGET],
        dtype={"BlockId": str},
        chunksize=CHUNK_SIZE,
    )

    for event_chunk, label_chunk in itertools.zip_longest(
        event_chunks, label_chunks
    ):
        if event_chunk is None or label_chunk is None:
            raise ValueError("The HDFS event and label files have different row counts.")
        if len(event_chunk) != len(label_chunk):
            raise ValueError("The HDFS event and label chunks have different sizes.")
        if not event_chunk["BlockId"].reset_index(drop=True).equals(
            label_chunk["BlockId"].reset_index(drop=True)
        ):
            raise ValueError(
                f"BlockId order differs between HDFS files near row {row_count}."
            )

        labels = label_chunk[TARGET].map(LABEL_MAPPING)
        event_labels = event_chunk["Label"].map(EVENT_LABEL_MAPPING)
        if labels.isna().any():
            invalid = label_chunk.loc[labels.isna(), TARGET].unique().tolist()
            raise ValueError(f"Unexpected HDFS target labels: {invalid}")
        if event_labels.isna().any() or not event_labels.equals(labels):
            raise ValueError(
                f"Event labels do not match anomaly labels near row {row_count}."
            )

        targets.append(labels.to_numpy(dtype=np.int8))
        row_count += len(label_chunk)

    if row_count == 0:
        raise ValueError("The HDFS datasets contain no rows.")
    return np.concatenate(targets), row_count


def main():
    event_columns = pd.read_csv(EVENTS_PATH, nrows=0).columns
    label_columns = pd.read_csv(LABELS_PATH, nrows=0).columns
    missing_features = set(FEATURE_COLUMNS).difference(event_columns)
    if missing_features:
        raise ValueError(f"Missing HDFS event features: {sorted(missing_features)}")
    if not {"BlockId", "Label"}.issubset(event_columns):
        raise ValueError("The HDFS event matrix must contain BlockId and Label.")
    if not {"BlockId", TARGET}.issubset(label_columns):
        raise ValueError("The HDFS anomaly labels must contain BlockId and Label.")

    y, row_count = load_and_validate_targets()
    train_indices, test_indices = train_test_split(
        np.arange(row_count),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    train_mask = np.zeros(row_count, dtype=bool)
    train_mask[train_indices] = True

    scaler = StandardScaler()
    offset = 0
    for features in read_feature_chunks():
        end = offset + len(features)
        train_features = features.loc[train_mask[offset:end]]
        if train_features.isna().any().any():
            raise ValueError("Missing values found in HDFS event-count features.")
        if not train_features.empty:
            scaler.partial_fit(train_features)
        offset = end
    if offset != row_count:
        raise ValueError("HDFS event feature row count changed during preprocessing.")

    os.makedirs(OUT_DIR, exist_ok=True)
    train_path = os.path.join(OUT_DIR, "train.csv")
    test_path = os.path.join(OUT_DIR, "test.csv")
    train_written = False
    test_written = False
    offset = 0

    for features in read_feature_chunks():
        end = offset + len(features)
        if features.isna().any().any():
            raise ValueError("Missing values found in HDFS event-count features.")
        scaled = pd.DataFrame(
            scaler.transform(features),
            columns=FEATURE_COLUMNS,
        )
        scaled[TARGET] = y[offset:end]
        chunk_train_mask = train_mask[offset:end]
        train_part = scaled.loc[chunk_train_mask]
        test_part = scaled.loc[~chunk_train_mask]

        if not train_part.empty:
            train_part.to_csv(
                train_path,
                mode="a" if train_written else "w",
                header=not train_written,
                index=False,
            )
            train_written = True
        if not test_part.empty:
            test_part.to_csv(
                test_path,
                mode="a" if test_written else "w",
                header=not test_written,
                index=False,
            )
            test_written = True
        offset = end

    if offset != row_count or not train_written or not test_written:
        raise ValueError("HDFS output row counts are incomplete.")

    print("Feature columns:", FEATURE_COLUMNS)
    print("Train shape:", (len(train_indices), len(FEATURE_COLUMNS) + 1))
    print("Test shape:", (len(test_indices), len(FEATURE_COLUMNS) + 1))
    report_split("Train", y[train_indices])
    report_split("Test", y[test_indices])
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
