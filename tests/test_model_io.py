from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.model_io import load_trusted_model, predict_one, save_model


class FixedClassifier:
    feature_names_in_ = np.array(["momentum", "attention"])
    classes_ = np.array([2, 0])
    n_features_in_ = 2

    def predict(self, data):
        if tuple(data.columns) != tuple(self.feature_names_in_):
            raise ValueError("Unexpected feature order")
        return np.array([2])

    def predict_proba(self, _data):
        return np.array([[0.75, 0.25]])


class ModelArtifactTests(unittest.TestCase):
    def test_one_row_survives_roundtrip_and_checks_schema(self):
        model = FixedClassifier()
        row = {"attention": 1.2, "momentum": 0.5}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.joblib"
            save_model(path, model, model.feature_names_in_, target="y_next", trained_through="2026-12-11")
            artifact = load_trusted_model(path)
            self.assertEqual(artifact["features"], ("momentum", "attention"))
            self.assertEqual(predict_one(artifact, row), {
                "label": 2, "direction": "涨", "target": "y_next", "probabilities": {"涨": 0.75, "跌": 0.25},
            })
            with self.assertRaisesRegex(ValueError, "missing=.*attention"):
                predict_one(artifact, {"momentum": 0.5})
            with self.assertRaisesRegex(ValueError, "feature order"):
                save_model(path, model, reversed(model.feature_names_in_), target="y_next",
                           trained_through="2026-12-11")
