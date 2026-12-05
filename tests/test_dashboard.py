import json
from pathlib import Path
import shutil
import tempfile
import unittest

from app.dashboard import _load_counts, _load_metrics


ROOT = Path(__file__).resolve().parents[1]


class DashboardMetricTests(unittest.TestCase):
    def test_nsl_kdd_confusion_matrices_use_saved_counts(self):
        source_results = json.loads(
            (ROOT / "results" / "nsl_kdd_results.json").read_text(
                encoding="utf-8-sig"
            )
        )
        rows, warnings = _load_metrics(ROOT)
        actual = {
            row["model"]: row["confusion_matrix"]
            for row in rows
            if row["dataset"] == "NSL-KDD"
        }

        self.assertEqual(warnings, [])
        for result in source_results:
            with self.subTest(model=result["model"]):
                expected = [
                    [result["tn"], result["fp"]],
                    [result["fn"], result["tp"]],
                ]
                self.assertEqual(actual[result["model"]], expected)

    def test_kaggle_counts_fall_back_to_saved_summary_without_raw_data(self):
        summary_path = ROOT / "results" / "kaggle_dataset_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            temporary_summary = project_root / "results" / summary_path.name
            temporary_summary.parent.mkdir()
            shutil.copyfile(summary_path, temporary_summary)

            counts = _load_counts("Kaggle", project_root)

        self.assertEqual(counts["total"], summary["total_records"])
        self.assertEqual(counts["normal"], summary["normal_records"])
        self.assertEqual(counts["anomaly"], summary["anomaly_records"])
        self.assertEqual(
            Path(counts["source"]).as_posix(),
            "results/kaggle_dataset_summary.json",
        )
        self.assertEqual(counts["total"], counts["normal"] + counts["anomaly"])


if __name__ == "__main__":
    unittest.main()
