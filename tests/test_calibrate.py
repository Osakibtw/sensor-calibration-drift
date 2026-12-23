import unittest
from pathlib import Path

import numpy as np
from calibrate import FEATURES, TARGET, chronological_split, evaluate, load_data, score


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data(Path("data/AirQualityUCI.csv"))
        cls.train, cls.test = chronological_split(cls.data)

    def test_cleaning(self):
        self.assertTrue(self.data.timestamp.is_monotonic_increasing)
        self.assertFalse((self.data[[TARGET, *FEATURES]] == -200).any().any())
        self.assertTrue(self.data[TARGET].isna().any())
        self.assertGreater(len(self.data), 9000)

    def test_temporal_split(self):
        self.assertLess(self.train.timestamp.max(), self.test.timestamp.min())
        self.assertFalse(self.train[TARGET].isna().any())
        self.assertFalse(self.test[TARGET].isna().any())

    def test_reference_leakage(self):
        self.assertNotIn(TARGET, FEATURES)
        self.assertFalse(any("(GT)" in col for col in FEATURES))

    def test_metrics(self):
        self.assertEqual(score(np.array([1, 2, 3]), np.array([1, 2, 3]))["mae"], 0)

    def test_end_to_end(self):
        results, predictions = evaluate(self.train, self.test)
        self.assertEqual(len(predictions), len(self.test))
        self.assertEqual(set(results), {"median", "one_sensor_ridge", "array_gradient_boosting"})
        self.assertTrue(np.isfinite(predictions["array_gradient_boosting"]).all())
        self.assertGreaterEqual(results["array_gradient_boosting"]["rmse"], 0)


if __name__ == "__main__":
    unittest.main()
