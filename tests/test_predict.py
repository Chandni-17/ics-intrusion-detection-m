import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.predict import load_predictor


ROOT = Path(__file__).resolve().parents[1]
KAGGLE_RAW = ROOT / "data" / "raw" / "kaggle_intrusion" / "cybersecurity_intrusion_data.csv"
HDFS_EVENTS = ROOT / "data" / "raw" / "hdfs_v1" / "Event_occurrence_matrix.csv"
HDFS_LABELS = ROOT / "data" / "raw" / "hdfs_v1" / "anomaly_label.csv"
MODEL_FILES = {
    ("kaggle", "decision_tree"): "decision_tree.joblib",
    ("kaggle", "svm_rbf"): "svm_rbf.joblib",
    ("hdfs", "decision_tree"): "decision_tree.joblib",
    ("hdfs", "svm_linear"): "svm_linear.joblib",
}


class InferencePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipelines = {
            ("kaggle", "decision_tree"): load_predictor("kaggle", "decision_tree"),
            ("kaggle", "svm_rbf"): load_predictor("kaggle", "svm_rbf"),
            ("hdfs", "decision_tree"): load_predictor("hdfs", "decision_tree"),
            ("hdfs", "svm_linear"): load_predictor("hdfs", "svm_linear"),
        }

    def test_kaggle_single_batch_and_unknown_category(self):
        records = pd.read_csv(KAGGLE_RAW, nrows=3)
        pipeline = self.pipelines[("kaggle", "decision_tree")]

        single = pipeline.predict(records.iloc[0].to_dict())
        batch = pipeline.predict(records)
        self.assertEqual(len(single), 1)
        self.assertEqual(len(batch), 3)
        self.assertIn("probability_attack", batch.columns)

        unseen = records.iloc[[0]].copy()
        unseen["protocol_type"] = "UNSEEN_PROTOCOL"
        self.assertEqual(len(pipeline.predict(unseen)), 1)

    def test_svm_outputs_decision_scores_not_probabilities(self):
        record = pd.read_csv(KAGGLE_RAW, nrows=1)
        result = self.pipelines[("kaggle", "svm_rbf")].predict(record)
        self.assertIn("decision_score_class_1", result.columns)
        self.assertFalse(any(column.startswith("probability_") for column in result))

    def test_each_hdfs_model_accepts_a_single_record(self):
        record = pd.read_csv(HDFS_EVENTS, nrows=1)
        for model_name in ("decision_tree", "svm_linear"):
            with self.subTest(model=model_name):
                result = self.pipelines[("hdfs", model_name)].predict(record.iloc[0].to_dict())
                self.assertEqual(len(result), 1)
                self.assertIn(result.iloc[0]["predicted_label"], {"Normal", "Anomaly"})
                if model_name == "svm_linear":
                    self.assertIn("decision_score_class_1", result.columns)
                    self.assertFalse(
                        any(column.startswith("probability_") for column in result)
                    )

    def test_invalid_kaggle_inputs_are_rejected(self):
        record = pd.read_csv(KAGGLE_RAW, nrows=1)
        pipeline = self.pipelines[("kaggle", "decision_tree")]
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            pipeline.predict(record.drop(columns=["failed_logins"]))
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            pipeline.predict(record.assign(unexpected_feature=1))
        with self.assertRaisesRegex(ValueError, "finite numeric values"):
            pipeline.predict(record.assign(network_packet_size="invalid"))
        with self.assertRaisesRegex(ValueError, "categorical strings"):
            pipeline.predict(record.assign(protocol_type=None))

    def test_invalid_hdfs_inputs_and_model_pair_are_rejected(self):
        record = pd.read_csv(HDFS_EVENTS, nrows=1)
        pipeline = self.pipelines[("hdfs", "decision_tree")]
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            pipeline.predict(record.drop(columns=["E29"]))
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            pipeline.predict(record.assign(unexpected_feature=1))
        with self.assertRaisesRegex(ValueError, "finite non-negative numeric values"):
            pipeline.predict(record.assign(E1=-1))
        with self.assertRaisesRegex(ValueError, "not available for dataset"):
            load_predictor("kaggle", "svm_linear")

    def test_kaggle_all_held_out_predictions_match_processed_test(self):
        raw = pd.read_csv(KAGGLE_RAW)
        target = raw["attack_detected"].astype(int)
        _, test_indices = train_test_split(
            np.arange(len(raw)),
            test_size=0.2,
            random_state=42,
            stratify=target,
        )
        raw_test = raw.iloc[test_indices]
        processed_test = pd.read_csv(
            ROOT / "data" / "processed" / "kaggle" / "test.csv"
        )

        for model_name in ("decision_tree", "svm_rbf"):
            with self.subTest(model=model_name):
                pipeline = self.pipelines[("kaggle", model_name)]
                raw_predictions = pipeline.predict(raw_test)[
                    "predicted_class"
                ].to_numpy()
                saved_model = joblib.load(
                    ROOT
                    / "models"
                    / "kaggle"
                    / MODEL_FILES[("kaggle", model_name)]
                )
                direct_predictions = saved_model.predict(
                    processed_test[pipeline.feature_columns]
                )
                self.assertEqual(len(raw_predictions), len(processed_test))
                np.testing.assert_array_equal(raw_predictions, direct_predictions)

    def test_hdfs_all_held_out_predictions_match_processed_test(self):
        label_names = pd.read_csv(HDFS_LABELS, usecols=["Label"])["Label"]
        labels = label_names.map({"Normal": 0, "Anomaly": 1}).to_numpy(dtype=np.int8)
        _, test_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
        test_mask = np.zeros(len(labels), dtype=bool)
        test_mask[test_indices] = True
        processed_test_path = ROOT / "data" / "processed" / "hdfs" / "test.csv"

        for model_name in ("decision_tree", "svm_linear"):
            with self.subTest(model=model_name):
                pipeline = self.pipelines[("hdfs", model_name)]
                raw_predictions = []
                offset = 0
                for chunk in pd.read_csv(HDFS_EVENTS, chunksize=25000):
                    end = offset + len(chunk)
                    selected = chunk.loc[test_mask[offset:end]]
                    if not selected.empty:
                        raw_predictions.append(
                            pipeline.predict(selected)["predicted_class"].to_numpy()
                        )
                    offset = end
                self.assertEqual(offset, len(labels))

                direct_predictions = []
                for chunk in pd.read_csv(processed_test_path, chunksize=25000):
                    direct_predictions.append(
                        pipeline.estimator.predict(chunk[pipeline.feature_columns])
                    )
                raw_predictions = np.concatenate(raw_predictions)
                direct_predictions = np.concatenate(direct_predictions)
                self.assertEqual(len(raw_predictions), len(direct_predictions))
                np.testing.assert_array_equal(raw_predictions, direct_predictions)


if __name__ == "__main__":
    unittest.main()
