"""Validate native model export and runtime loading without a real legacy artifact."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from app import main
from app.native_model import (
    NUMERIC_FEATURES, FORMAT_VERSION, load_native_artifact, native_paths,
    probe_matrix, sha256_file,
)


class FakeXGBRegressor:
    def predict(self, matrix):
        return 10 + np.asarray(matrix)[:, 0] * 0.2

    def save_model(self, path):
        Path(path).write_bytes(b"native-model")

    def load_model(self, path):
        if Path(path).read_bytes() != b"native-model":
            raise ValueError("broken model")


class NativeModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.legacy = Path(self.tmp.name) / "crowd_model.joblib"
        self.legacy.write_bytes(b"original-model")
        self.native, self.manifest = native_paths(self.legacy)
        self.features = list(NUMERIC_FEATURES)
        self.model = FakeXGBRegressor()
        fake_xgb = ModuleType("xgboost")
        fake_xgb.XGBRegressor = FakeXGBRegressor
        fake_xgb.__version__ = "3.3.0"
        patcher = patch.dict(sys.modules, {"xgboost": fake_xgb})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_pair(self):
        self.model.save_model(self.native)
        manifest = {
            "format_version": FORMAT_VERSION,
            "source_xgboost_version": "3.3.0",
            "legacy_sha256": sha256_file(self.legacy),
            "native_sha256": sha256_file(self.native),
            "features": self.features,
            "bus_capacity": 60,
            "reference_predictions": self.model.predict(probe_matrix(self.features)).tolist(),
        }
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_native_model_is_preferred_without_unpickling(self):
        self.write_pair()
        with patch.object(main, "MODEL_PATH", self.legacy), patch.object(
            main.joblib, "load", side_effect=AssertionError("legacy must not load")
        ):
            model, features, _ = main.load_ml_artifacts()
        self.assertIsInstance(model, FakeXGBRegressor)
        self.assertEqual(features, self.features)

    def test_native_file_hash_mismatch_is_rejected(self):
        self.write_pair()
        self.native.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "does not match manifest"):
            load_native_artifact(self.legacy)

    def test_changed_legacy_artifact_invalidates_native_copy(self):
        self.write_pair()
        self.legacy.write_bytes(b"newly-trained-model")
        with self.assertRaisesRegex(ValueError, "stale"):
            load_native_artifact(self.legacy)

    def test_prediction_mismatch_is_rejected(self):
        manifest = self.write_pair()
        manifest["reference_predictions"][0] += 1.0
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differ"):
            load_native_artifact(self.legacy)

    def test_invalid_native_pair_falls_back_to_legacy(self):
        self.native.write_bytes(b"partial-native")
        with patch.object(main, "MODEL_PATH", self.legacy), patch.object(
            main.joblib, "load", return_value={"model": self.model, "features": self.features}
        ), self.assertLogs(main.logger, level="ERROR"):
            model, features, _ = main.load_ml_artifacts()
        self.assertIs(model, self.model)
        self.assertEqual(features, self.features)

    def test_migration_preserves_original_and_never_overwrites(self):
        # Import while the mock XGBoost module is active; remove the imported
        # script afterwards so unrelated tests cannot inherit the test double.
        sys.modules.pop("ml.migrate_legacy_model", None)
        migration = importlib.import_module("ml.migrate_legacy_model")
        self.addCleanup(sys.modules.pop, "ml.migrate_legacy_model", None)
        original = self.legacy.read_bytes()
        with patch.object(migration, "MODEL_PATH", self.legacy), patch.object(
            migration, "SOURCE_GIT_BLOB", migration.git_blob_hash(self.legacy)
        ), patch.object(migration.joblib, "load", return_value={
            "model": self.model, "features": self.features, "bus_capacity": 60,
        }):
            migration.migrate()
            self.assertEqual(self.legacy.read_bytes(), original)
            self.assertTrue(self.native.is_file())
            self.assertTrue(self.manifest.is_file())
            self.assertIsInstance(load_native_artifact(self.legacy)["model"], FakeXGBRegressor)
            with self.assertRaises(FileExistsError):
                migration.migrate()


if __name__ == "__main__":
    unittest.main()
