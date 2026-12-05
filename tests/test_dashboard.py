import json
from pathlib import Path
import unittest

from app.dashboard import _load_metrics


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


if __name__ == "__main__":
    unittest.main()
