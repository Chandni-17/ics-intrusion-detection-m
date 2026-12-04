"""Raw-record inference for the persisted Kaggle and HDFS anomaly models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


_MODEL_FILES = {
    ("kaggle", "decision_tree"): "decision_tree.joblib",
    ("kaggle", "svm_rbf"): "svm_rbf.joblib",
    ("hdfs", "decision_tree"): "decision_tree.joblib",
    ("hdfs", "svm_linear"): "svm_linear.joblib",
}

_METADATA_FILES = {
    ("kaggle", "decision_tree"): "decision_tree.metadata.json",
    ("kaggle", "svm_rbf"): "svm_rbf.metadata.json",
    ("hdfs", "decision_tree"): "decision_tree.metadata.json",
    ("hdfs", "svm_linear"): "svm_linear.metadata.json",
}


def _as_frame(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        frame = records.copy()
    elif isinstance(records, Mapping):
        frame = pd.DataFrame([records])
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        if not records:
            raise ValueError("At least one input record is required.")
        if any(not isinstance(record, Mapping) for record in records):
            raise TypeError("Record batches must contain mappings with named fields.")
        frame = pd.DataFrame.from_records(records)
    else:
        raise TypeError(
            "records must be a pandas DataFrame, a record mapping, "
            "or a sequence of record mappings."
        )

    if frame.empty:
        raise ValueError("At least one input record is required.")
    if frame.columns.duplicated().any():
        raise ValueError("Input records must not contain duplicate column names.")
    if not all(isinstance(column, str) for column in frame.columns):
        raise ValueError("All input column names must be strings.")
    return frame


def _validate_schema(
    frame: pd.DataFrame,
    required_columns: Sequence[str],
    ignored_columns: Sequence[str],
) -> pd.DataFrame:
    present = set(frame.columns)
    required = set(required_columns)
    allowed = required | set(ignored_columns)
    missing = sorted(required - present)
    unexpected = sorted(present - allowed)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if unexpected:
        raise ValueError(f"Unexpected columns: {unexpected}")
    return frame.loc[:, list(required_columns)].copy()


def _numeric_features(
    frame: pd.DataFrame, columns: Sequence[str], *, nonnegative: bool = False
) -> pd.DataFrame:
    converted = pd.DataFrame(index=frame.index)
    for column in columns:
        try:
            values = pd.to_numeric(frame[column], errors="coerce")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Column {column!r} must contain finite numeric values."
            ) from error
        numeric_values = values.to_numpy(dtype=np.float64, na_value=np.nan)
        invalid = ~np.isfinite(numeric_values)
        if nonnegative:
            invalid |= numeric_values < 0
        if invalid.any():
            invalid_rows = frame.index[np.flatnonzero(invalid)].tolist()[:5]
            constraint = (
                "finite non-negative numeric values"
                if nonnegative
                else "finite numeric values"
            )
            raise ValueError(
                f"Column {column!r} must contain {constraint}; "
                f"invalid row indices include {invalid_rows}."
            )
        converted[column] = numeric_values
    return converted


class InferencePipeline:
    """A loaded model and its matching fitted preprocessing artifacts."""

    def __init__(
        self,
        dataset: str,
        model_name: str,
        estimator: Any,
        preprocessor: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        self.dataset = dataset
        self.model_name = model_name
        self._estimator = estimator
        self._preprocessor = preprocessor
        self._metadata = metadata
        self.feature_columns = list(metadata["feature_columns"])
        self._target_column = metadata["target_column"]
        mapping = metadata["class_mapping"]
        self._class_labels = {
            int(class_id): label for label, class_id in mapping.items()
        }

        model_features = list(getattr(estimator, "feature_names_in_", []))
        if model_features != self.feature_columns:
            raise ValueError(
                f"Saved model feature order does not match metadata for "
                f"{dataset}/{model_name}."
            )
        if set(estimator.classes_) != set(self._class_labels):
            raise ValueError(
                f"Saved model classes do not match metadata for {dataset}/{model_name}."
            )

        saved_features = list(preprocessor["feature_columns"])
        if saved_features != self.feature_columns:
            raise ValueError(
                f"Saved preprocessor feature order does not match metadata for "
                f"{dataset}/{model_name}."
            )

        if dataset == "kaggle":
            self._numeric_columns = list(preprocessor["numeric_columns"])
            self._categorical_columns = list(preprocessor["categorical_columns"])
            self._required_raw_columns = (
                self._numeric_columns + self._categorical_columns
            )
            self._ignored_columns = (
                list(preprocessor["identifier_columns"]) + [self._target_column]
            )
            if getattr(preprocessor["encoder"], "handle_unknown", None) != "ignore":
                raise ValueError("The saved Kaggle encoder must ignore unknown categories.")
        else:
            self._numeric_columns = []
            self._categorical_columns = []
            self._required_raw_columns = list(preprocessor["feature_columns"])
            self._ignored_columns = (
                list(preprocessor["identifier_columns"])
                + list(preprocessor["excluded_columns"])
            )

    @property
    def estimator(self) -> Any:
        """Return the loaded estimator for inspection or direct comparison."""
        return self._estimator

    def transform(
        self,
        records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    ) -> pd.DataFrame:
        """Validate and transform raw records into the saved model's feature schema."""
        frame = _as_frame(records)
        raw = _validate_schema(
            frame, self._required_raw_columns, self._ignored_columns
        )

        if self.dataset == "kaggle":
            numeric = _numeric_features(raw, self._numeric_columns)
            categorical = raw.loc[:, self._categorical_columns].copy()
            for column, fill_value in self._preprocessor["fill_values"].items():
                if column not in categorical:
                    raise ValueError(
                        f"Saved Kaggle missing-value rule references unknown "
                        f"column {column!r}."
                    )
                categorical[column] = categorical[column].astype(object).where(
                    categorical[column].notna(), fill_value
                )
            for column in self._categorical_columns:
                invalid = categorical[column].map(
                    lambda value: not isinstance(value, str)
                )
                if invalid.any():
                    invalid_rows = categorical.index[invalid].tolist()[:5]
                    raise ValueError(
                        f"Column {column!r} must contain categorical strings; "
                        f"invalid row indices include {invalid_rows}."
                    )

            scaled = self._preprocessor["scaler"].transform(numeric)
            encoded = self._preprocessor["encoder"].transform(categorical)
            numeric_frame = pd.DataFrame(
                scaled, columns=self._numeric_columns, index=raw.index
            )
            encoded_columns = self._preprocessor["encoder"].get_feature_names_out(
                self._categorical_columns
            )
            categorical_frame = pd.DataFrame(
                encoded, columns=encoded_columns, index=raw.index
            )
            transformed = pd.concat([numeric_frame, categorical_frame], axis=1)
            transformed = transformed.loc[:, self.feature_columns]
        else:
            numeric = _numeric_features(
                raw, self._required_raw_columns, nonnegative=True
            )
            scaled = self._preprocessor["scaler"].transform(numeric)
            transformed = pd.DataFrame(
                scaled,
                columns=self.feature_columns,
                index=raw.index,
            )

        values = transformed.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Preprocessing produced non-finite model features.")
        return transformed

    def predict(
        self,
        records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    ) -> pd.DataFrame:
        """Return predicted classes/labels and estimator confidence outputs.

        ``probability_*`` columns are estimator probability estimates and are
        not separately calibrated. ``decision_score_class_1`` is an uncalibrated
        SVM margin, not a probability; positive values favor class 1.
        """
        features = self.transform(records)
        predicted = self._estimator.predict(features)
        result = pd.DataFrame(
            {
                "predicted_class": predicted.astype(int),
                "predicted_label": [
                    self._class_labels[int(class_id)] for class_id in predicted
                ],
            },
            index=features.index,
        )

        if hasattr(self._estimator, "predict_proba"):
            probabilities = self._estimator.predict_proba(features)
            for column_index, class_id in enumerate(self._estimator.classes_):
                label = self._class_labels[int(class_id)].lower()
                result[f"probability_{label}"] = probabilities[:, column_index]
        elif hasattr(self._estimator, "decision_function"):
            scores = np.asarray(self._estimator.decision_function(features))
            if scores.ndim != 1:
                raise ValueError(
                    "Only binary decision scores are supported by this inference API."
                )
            result["decision_score_class_1"] = scores
        return result


def load_predictor(
    dataset: str,
    model_name: str,
    *,
    project_root: str | Path | None = None,
) -> InferencePipeline:
    """Load one supported dataset/model pair and its matching artifacts.

    ``model_name`` is ``decision_tree`` or ``svm_rbf`` for Kaggle, and
    ``decision_tree`` or ``svm_linear`` for HDFS.
    """
    key = (dataset, model_name)
    if key not in _MODEL_FILES:
        if dataset not in {"kaggle", "hdfs"}:
            raise ValueError("dataset must be 'kaggle' or 'hdfs'.")
        valid = sorted(name for data, name in _MODEL_FILES if data == dataset)
        if any(name == model_name for data, name in _MODEL_FILES if data != dataset):
            raise ValueError(
                f"Model {model_name!r} is not available for dataset {dataset!r}; "
                f"choose one of {valid}."
            )
        raise ValueError(
            f"Unsupported model {model_name!r} for dataset {dataset!r}; "
            f"choose one of {valid}."
        )

    root = (
        Path(project_root)
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    model_dir = root / "models" / dataset
    estimator = joblib.load(model_dir / _MODEL_FILES[key])
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    metadata_path = model_dir / _METADATA_FILES[key]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("dataset", "").lower() != dataset:
        raise ValueError(f"Metadata dataset does not match requested dataset {dataset!r}.")
    return InferencePipeline(dataset, model_name, estimator, preprocessor, metadata)


def predict_records(
    dataset: str,
    model_name: str,
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    """Load a model and return predictions for one record or a batch of records."""
    return load_predictor(dataset, model_name, project_root=project_root).predict(
        records
    )
