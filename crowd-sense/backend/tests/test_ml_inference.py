"""Regression checks for loading and serving the existing numeric crowd model."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import main


FEATURES = [
    "route_count", "hub_score", "day_of_week", "is_weekend", "hour",
    "is_peak_hour", "stop_progress", "hour_sin", "hour_cos", "day_sin", "day_cos",
]


class NumericModel:
    def predict(self, matrix):
        values = np.asarray(matrix)
        assert values.shape[1] == len(FEATURES)
        return 12 + values[:, 0]


class NamedModel(NumericModel):
    feature_names_in_ = np.array(FEATURES)

    def predict(self, matrix):
        assert list(matrix.columns) == FEATURES
        return super().predict(matrix)


class BrokenModel:
    def predict(self, matrix):
        raise RuntimeError("test prediction error")


class MLInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.model_file = root / "crowd_model.joblib"
        self.model_file.touch()
        self.metrics_file = root / "model_metrics.json"
        self.metrics_file.write_text(json.dumps({
            "best_model": "XGBoost", "models": {"XGBoost": {"MAE": 3.33}}
        }), encoding="utf-8")
        for key, value in (
            ("MODEL_PATH", self.model_file), ("METRICS_PATH", self.metrics_file),
        ):
            patcher = patch.object(main, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_feature_values_and_order(self):
        row = main._feature_row(
            {"route_count": 0, "hub_score": 0, "stop_progress": 0}, 1, 8
        )
        self.assertEqual((row["route_count"], row["hub_score"], row["stop_progress"]), (0, 0, 0))
        self.assertAlmostEqual(row["hour_sin"], math.sin(2 * math.pi * 8 / 24))
        self.assertAlmostEqual(row["hour_cos"], math.cos(2 * math.pi * 8 / 24))
        self.assertAlmostEqual(row["day_sin"], math.sin(2 * math.pi / 7))
        self.assertAlmostEqual(row["day_cos"], math.cos(2 * math.pi / 7))
        self.assertEqual(row["is_peak_hour"], 1)
        self.assertEqual(row["is_weekend"], 0)
        out = main._model_predictions(
            NamedModel(), FEATURES, [{"route_count": 2}, {"route_count": 20}], 1, 8
        )
        self.assertEqual(out.tolist(), [14, 32])

    def test_load_valid_numeric_artifact_and_metrics(self):
        with patch.object(main.joblib, "load", return_value={
            "model": NumericModel(), "features": FEATURES, "bus_capacity": 60
        }):
            model, features, metrics = main.load_ml_artifacts()
        self.assertIsInstance(model, NumericModel)
        self.assertEqual(features, FEATURES)
        self.assertEqual(metrics["models"]["XGBoost"]["MAE"], 3.33)
        self.assertFalse(metrics["is_verified_real_world"])

    def test_missing_file_reports_fallback(self):
        self.model_file.unlink()
        with self.assertLogs(main.logger, level="WARNING"):
            model, _, metrics = main.load_ml_artifacts()
        self.assertIsNone(model)
        self.assertEqual(metrics["models"], {})

    def test_unsupported_feature_schema_does_not_pass_validation(self):
        with patch.object(main.joblib, "load", return_value={
            "model": NumericModel(), "features": FEATURES + ["route_id"],
        }), self.assertLogs(main.logger, level="ERROR"):
            model, _, _ = main.load_ml_artifacts()
        self.assertIsNone(model)

    def test_failed_startup_prediction_does_not_report_loaded(self):
        with patch.object(main.joblib, "load", return_value={
            "model": BrokenModel(), "features": FEATURES,
        }), self.assertLogs(main.logger, level="ERROR"):
            model, _, _ = main.load_ml_artifacts()
        self.assertIsNone(model)

    def test_predictions_and_health_distinguish_ml_and_fallback(self):
        with patch.object(main, "ML_MODEL", NumericModel()), \
             patch.object(main, "FEATURE_COLS", FEATURES), \
             patch.object(main, "PREDICTION_MODE", "ml"):
            result = main.predict_batch([{"route_count": 2}, {"route_count": 20}], 1, 8)
            self.assertEqual(result, [14, 32])
            self.assertEqual(main.health_check()["prediction_mode"], "ml")
            self.assertEqual(main.health_check()["feature_count"], 11)
            with patch.object(main, "ML_MODEL", BrokenModel()), self.assertLogs(main.logger, level="ERROR"):
                fallback = main.predict_batch([{"route_count": 2}], 1, 8)
                self.assertEqual(len(fallback), 1)
                health = main.health_check()
                self.assertEqual(health["prediction_mode"], "heuristic_fallback")
                self.assertEqual(health["model_metrics"]["models"], {})


if __name__ == "__main__":
    unittest.main()
