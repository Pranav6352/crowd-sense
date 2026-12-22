"""Export the trusted repository's legacy XGBoost model without retraining.

Run from the backend directory in a separate XGBoost 3.3.0 environment:
    python -m ml.migrate_legacy_model
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import xgboost
from xgboost import XGBRegressor

from app.native_model import (
    FORMAT_VERSION, native_paths, predict_matrix, probe_matrix,
    sha256_file, validate_native_features, verify_parity,
)

MODEL_PATH = Path(__file__).resolve().parent / "crowd_model.joblib"
SOURCE_XGBOOST_VERSION = "3.3.0"
# Both embedded version fields in this trusted GitHub blob report 3.3.0.
SOURCE_GIT_BLOB = "aca4b4f4e6657582e397c13e778b19e39050af18"


def git_blob_hash(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def migrate() -> None:
    if xgboost.__version__ != SOURCE_XGBOOST_VERSION:
        raise RuntimeError(
            f"Use XGBoost {SOURCE_XGBOOST_VERSION} to export this legacy artifact; "
            f"found {xgboost.__version__}."
        )
    if git_blob_hash(MODEL_PATH) != SOURCE_GIT_BLOB:
        raise RuntimeError("Legacy file differs from the inspected GitHub artifact. Stop and verify its version.")
    model_path, manifest_path = native_paths(MODEL_PATH)
    if model_path.exists() or manifest_path.exists():
        raise FileExistsError("A native model or manifest already exists; no files were overwritten.")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = validate_native_features(artifact["features"])
    if not isinstance(model, XGBRegressor) or artifact.get("bus_capacity") != 60:
        raise ValueError("Unexpected model type or capacity; migration aborted")
    matrix = probe_matrix(features)
    reference = predict_matrix(model, matrix, features)

    # Stage both outputs in a temporary directory. Test before publishing.
    with TemporaryDirectory(dir=MODEL_PATH.parent) as tmp:
        staged_model = Path(tmp) / model_path.name
        staged_manifest = Path(tmp) / manifest_path.name
        model.save_model(str(staged_model))
        reloaded = XGBRegressor()
        reloaded.load_model(str(staged_model))
        verify_parity(reference, predict_matrix(reloaded, matrix, features))

        manifest = {
            "format_version": FORMAT_VERSION,
            "source_xgboost_version": SOURCE_XGBOOST_VERSION,
            "legacy_sha256": sha256_file(MODEL_PATH),
            "native_sha256": sha256_file(staged_model),
            "features": features,
            "bus_capacity": 60,
            "reference_predictions": reference.tolist(),
        }
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Publish without overwriting an existing artifact.
        # A partial pair is rejected by the runtime loader.
        with model_path.open("xb") as target:
            target.write(staged_model.read_bytes())
        with manifest_path.open("x", encoding="utf-8") as target:
            target.write(staged_manifest.read_text(encoding="utf-8"))

    print(f"Migration successful: {len(reference)} prediction parity checks passed.")
    print(f"Created: {model_path.name} and {manifest_path.name}")
    print("The original crowd_model.joblib was not changed.")


if __name__ == "__main__":
    migrate()
