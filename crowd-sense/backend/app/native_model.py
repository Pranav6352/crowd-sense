"""Portable format and parity checks for the existing 11-feature XGBoost model."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

NUMERIC_FEATURES = (
    "route_count", "hub_score", "day_of_week", "is_weekend", "hour",
    "is_peak_hour", "stop_progress", "hour_sin", "hour_cos", "day_sin", "day_cos",
)
FORMAT_VERSION = 1


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_paths(legacy_path: Path) -> tuple[Path, Path]:
    return legacy_path.with_suffix(".ubj"), legacy_path.with_suffix(".manifest.json")


def validate_native_features(features) -> list[str]:
    if (
        not isinstance(features, list)
        or not all(isinstance(name, str) for name in features)
        or len(features) != len(NUMERIC_FEATURES)
        or set(features) != set(NUMERIC_FEATURES)
    ):
        raise ValueError("Native format requires the existing 11-feature numeric schema")
    return features


def probe_matrix(features: list[str]) -> np.ndarray:
    """A fixed grid covering weekday/weekend, off-peak/peak and trip positions."""
    rows = []
    for day in range(7):
        for hour in (6, 8, 12, 17, 20, 22):
            for count, hub, progress in (
                (0, 0.0, 0.0), (2, 0.2, 0.25), (10, 0.5, 0.5),
                (25, 0.9, 0.75), (40, 1.0, 1.0),
            ):
                row = {
                    "route_count": count, "hub_score": hub, "day_of_week": day,
                    "is_weekend": int(day >= 5), "hour": hour,
                    "is_peak_hour": int(8 <= hour <= 11 or 17 <= hour <= 20),
                    "stop_progress": progress,
                    "hour_sin": math.sin(2 * math.pi * hour / 24),
                    "hour_cos": math.cos(2 * math.pi * hour / 24),
                    "day_sin": math.sin(2 * math.pi * day / 7),
                    "day_cos": math.cos(2 * math.pi * day / 7),
                }
                rows.append([row[col] for col in features])
    return np.asarray(rows, dtype=float)


def predict_matrix(model, matrix: np.ndarray, features: list[str]) -> np.ndarray:
    """Preserve fitted column names and verify prediction shape and finiteness."""
    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is None and hasattr(model, "get_booster"):
        fitted_names = model.get_booster().feature_names
    if fitted_names is not None:
        if list(fitted_names) != features:
            raise ValueError("Saved feature order does not match fitted model")
        import pandas as pd
        matrix = pd.DataFrame(matrix, columns=features)
    predictions = np.asarray(model.predict(matrix), dtype=float)
    if predictions.shape != (len(matrix),) or not np.all(np.isfinite(predictions)):
        raise ValueError("Model returned invalid predictions")
    return predictions


def verify_parity(expected, actual: np.ndarray) -> None:
    expected = np.asarray(expected, dtype=float)
    if expected.shape != actual.shape or not np.all(np.isfinite(expected)):
        raise ValueError("Invalid model reference predictions")
    if not np.allclose(expected, actual, rtol=1e-6, atol=1e-5):
        raise ValueError("Native model predictions differ from the migration reference")
    if not np.array_equal(np.clip(np.rint(expected), 4, 60), np.clip(np.rint(actual), 4, 60)):
        raise ValueError("Native model changes the rounded passenger estimates")


def load_native_artifact(legacy_path: Path) -> dict:
    """Load native XGBoost only if hashes, schema and reference predictions agree."""
    model_path, manifest_path = native_paths(legacy_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported native model manifest version")
    features = validate_native_features(manifest["features"])
    if manifest.get("bus_capacity") != 60:
        raise ValueError("Unexpected capacity in native model manifest")
    if sha256_file(model_path) != manifest["native_sha256"]:
        raise ValueError("Native model file does not match manifest")
    if legacy_path.is_file() and sha256_file(legacy_path) != manifest["legacy_sha256"]:
        raise ValueError("Legacy model changed after migration; native model is stale")

    from xgboost import XGBRegressor
    model = XGBRegressor()
    model.load_model(str(model_path))
    predictions = predict_matrix(model, probe_matrix(features), features)
    verify_parity(manifest["reference_predictions"], predictions)
    return {"model": model, "features": features, "bus_capacity": 60}
