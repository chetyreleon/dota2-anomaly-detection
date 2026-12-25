"""Small regression and smoke tests; run python -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd

from src.preprocessing import (
    FEATURES, FEATURES_V2, load_dataset, split_matches, engineer_features,
    scale_features, negative_transform, validate_dataset,
)
from src.models import classical_experiments, predictions_frame, rule_detectors
from src.autoencoder import Autoencoder, as_tensor, fit_autoencoder, score_autoencoder, reconstruct


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()
        cls.train, cls.test = split_matches(cls.df)
        cls.x_train, cls.x_test, cls.scaler = scale_features(cls.train, cls.test, FEATURES)

    def test_snapshot_and_disjoint_match_split(self):
        self.assertEqual(self.df.shape, (760, 19))
        self.assertEqual(self.df["match_id"].nunique(), 76)
        self.assertEqual((len(self.train), len(self.test)), (600, 160))
        self.assertFalse(set(self.train["match_id"]) & set(self.test["match_id"]))
        with self.assertRaises(ValueError):
            validate_dataset(self.df.iloc[:-1])

    def test_train_only_scaling(self):
        np.testing.assert_allclose(self.scaler.mean_, self.train[FEATURES].mean(), atol=1e-8)
        np.testing.assert_allclose(self.x_train.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(self.x_train.std(ddof=0), 1, atol=1e-12)
        self.assertTrue(self.x_test.index.equals(self.test.index))

    def test_direction(self):
        scaled = pd.DataFrame({"kills": [2., -2.], "deaths": [2., -2.]})
        expected = pd.DataFrame({"kills": [0., 2.], "deaths": [2., 0.]})
        pd.testing.assert_frame_equal(negative_transform(scaled), expected)

    def test_engineered_features(self):
        engineered = engineer_features(self.train)
        self.assertTrue(np.isfinite(engineered[FEATURES_V2]).all().all())
        self.assertTrue(engineered.index.equals(self.train.index))
        means = engineered.groupby(["match_id", "team_number"])["relative_gold_per_min"].mean()
        np.testing.assert_allclose(means, 1, atol=1e-12)
        row = engineered.iloc[0]
        self.assertAlmostEqual(row["kda"], (row["kills"] + row["assists"]) / max(row["deaths"], 1))
        self.assertAlmostEqual(row["deaths_per_min"], row["deaths"] / (row["duration"] / 60))

    def test_classical_scores_and_flags(self):
        detections = classical_experiments(self.train, self.test)
        self.assertEqual(len(detections), 8)
        for detection in detections.values():
            self.assertEqual(detection.train_scores.shape, (600,))
            self.assertEqual(detection.test_scores.shape, (160,))
            self.assertTrue(np.isfinite(detection.train_scores).all())
            self.assertTrue(np.isfinite(detection.test_scores).all())
            self.assertTrue(np.isfinite(detection.threshold))
        for name in ("KNN", "Negative KNN"):
            d = detections[name]
            self.assertAlmostEqual(d.threshold, np.quantile(d.train_scores, 0.95))
        self.assertNotEqual(detections["KNN"].threshold, detections["Negative KNN"].threshold)
        self.assertEqual(predictions_frame(detections, self.test.index).shape, (160, 8))

    def test_autoencoder_shapes_and_training(self):
        for dimension in (8, 9):
            import torch
            model = Autoencoder(dimension)
            self.assertEqual(tuple(model(torch.zeros(4, dimension)).shape), (4, dimension))
        model, history = fit_autoencoder(self.x_train, epochs=20)
        self.assertEqual(len(history), 20)
        self.assertLess(history[-1], history[0])
        self.assertEqual(reconstruct(model, self.x_test).shape, self.x_test.shape)
        detection = score_autoencoder(model, self.x_train, self.x_test)
        self.assertEqual(detection.flags.shape, (160,))
        self.assertTrue(np.isfinite(detection.test_scores).all())

    def test_rules(self):
        df = pd.DataFrame({"kills": [1, 12, 2, 0], "deaths": [16, 20, 10, 2],
                           "assists": [7, 5, 7, 19]})
        expected = [[True, True], [False, True], [False, False], [False, False]]
        self.assertEqual(rule_detectors(df).to_numpy().tolist(), expected)


if __name__ == "__main__":
    unittest.main()
