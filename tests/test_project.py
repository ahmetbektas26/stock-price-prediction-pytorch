from pathlib import Path
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_dataset_is_chronological_and_large_enough(self):
        data = pd.read_csv(ROOT / "data" / "finance-charts-apple.csv")
        dates = pd.to_datetime(data["Date"])
        self.assertGreaterEqual(len(data), 500)
        self.assertTrue(dates.is_monotonic_increasing)
        self.assertTrue(data["AAPL.Close"].notna().all())

    def test_required_results_exist_after_execution(self):
        expected = [
            "metrics.csv",
            "price_history.png",
            "training_loss.png",
            "actual_vs_predicted.png",
            "rmse_comparison.png",
        ]
        for filename in expected:
            path = ROOT / "results" / filename
            self.assertTrue(path.exists(), f"Missing result: {path}")
            self.assertGreater(path.stat().st_size, 0)

    def test_metrics_have_expected_models_and_columns(self):
        metrics = pd.read_csv(ROOT / "results" / "metrics.csv", index_col=0)
        self.assertEqual(set(metrics.index), {"Naive baseline", "LSTM", "GRU"})
        expected_columns = {
            "MSE",
            "RMSE",
            "MAE",
            "Directional Accuracy (%)",
            "Training Time (s)",
        }
        self.assertTrue(expected_columns.issubset(metrics.columns))
        self.assertTrue((metrics[["MSE", "RMSE", "MAE"]] >= 0).all().all())


if __name__ == "__main__":
    unittest.main()
