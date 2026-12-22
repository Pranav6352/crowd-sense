import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "hyderabad_transit.db"
MODEL_PATH = BASE_DIR / "ml" / "crowd_model.joblib"
METRICS_PATH = BASE_DIR / "ml" / "model_metrics.json"

DEFAULT_SEATING_CAPACITY = 42
DEFAULT_STANDING_CAPACITY = 18
DEFAULT_INTENDED_CAPACITY = 60  # Prototype fallback; mark verified per bus category.
DATA_SOURCE_LABEL = "synthetic"

CROWD_TIERS = (
    "Low",
    "Moderate",
    "High",
    "Very High",
    "Overcrowded",
    "Critical",
)


def classify_crowd_v2(
    passenger_count: float,
    intended_capacity: float = DEFAULT_INTENDED_CAPACITY,
    footboard_reported: bool = False,
) -> str:
    ratio = passenger_count / max(1.0, float(intended_capacity))
    if footboard_reported and ratio >= 1.20:
        return "Critical"
    if footboard_reported:
        return "Overcrowded"
    if ratio < 0.40:
        return "Low"
    if ratio < 0.75:
        return "Moderate"
    if ratio < 1.00:
        return "High"
    if ratio < 1.20:
        return "Very High"
    if ratio < 1.40:
        return "Overcrowded"
    return "Critical"


def build_training_dataset(sample_size: int = 45000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(DB_PATH)
    stops_df = pd.read_sql_query(
        "SELECT stop_id, stop_name, route_count, hub_score FROM stops",
        conn,
    )
    conn.close()

    sampled_stops = stops_df.sample(n=sample_size, replace=True, random_state=seed).reset_index(drop=True)

    days = rng.integers(0, 7, size=sample_size)
    hours = rng.integers(6, 23, size=sample_size)
    stop_sequence = rng.integers(1, 31, size=sample_size)
    stop_progress = np.round(stop_sequence / 30.0, 3)

    # Synthetic timeline for chronological splitting (no real GPS/ETM assumed).
    base_ts = pd.Timestamp("2026-10-01 06:00:00")
    timestamps = [
        base_ts + pd.Timedelta(days=int(d), hours=int(h - 6), minutes=int((s % 6) * 5))
        for d, h, s in zip(days, hours, stop_sequence)
    ]

    is_weekend = (days >= 5).astype(int)
    is_peak_hour = (
        ((is_weekend == 0) & (((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 20))))
        | ((is_weekend == 1) & ((hours >= 12) & (hours <= 18)))
    ).astype(int)

    day_multipliers = np.array([1.12, 1.05, 1.00, 1.03, 1.15, 0.85, 0.72])
    day_factor = day_multipliers[days]
    time_factor = np.where(
        is_weekend == 0,
        np.where(
            (hours >= 8) & (hours <= 10),
            1.55,
            np.where((hours >= 17) & (hours <= 20), 1.65, np.where((hours >= 11) & (hours <= 16), 0.90, 0.55)),
        ),
        np.where((hours >= 11) & (hours <= 19), 1.05, 0.50),
    )
    progress_curve = np.sin(np.pi * stop_progress) * 0.7 + 0.4

    hub_scores = sampled_stops["hub_score"].to_numpy(dtype=float)
    route_counts = sampled_stops["route_count"].to_numpy(dtype=float)
    headway_mins = np.clip(rng.normal(14.0 if is_peak_hour.mean() else 20.0, 5.0, size=sample_size), 4.0, 45.0)
    bus_delay_mins = np.clip(rng.exponential(4.0, size=sample_size) * (1.4 if is_peak_hour.mean() else 0.8), 0.0, 35.0)
    dwell_time_sec = np.clip(20.0 + hub_scores * 18.0 + rng.normal(0, 8.0, size=sample_size), 10.0, 120.0)

    # Allow >100% occupancy (standing + occasional footboard) without clamping to 60.
    base_passengers = 26.0 * np.maximum(hub_scores, 0.2) * day_factor * time_factor * progress_curve
    surge = np.where(headway_mins > 22.0, 7.0, 0.0) + np.where(bus_delay_mins > 12.0, 5.0, 0.0)
    noise = rng.normal(0, 5.0, size=sample_size)
    passenger_count = np.maximum(0.0, np.round(base_passengers + surge + noise))

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "route_id": "SYN_" + (route_counts.astype(int) % 25 + 1).astype(str),
            "stop_id": sampled_stops["stop_id"].astype(str),
            "stop_sequence": stop_sequence,
            "route_count": route_counts,
            "hub_score": hub_scores,
            "day_of_week": days,
            "is_weekend": is_weekend,
            "hour": hours,
            "is_peak_hour": is_peak_hour,
            "stop_progress": stop_progress,
            "headway_mins": np.round(headway_mins, 1),
            "bus_delay_mins": np.round(bus_delay_mins, 1),
            "dwell_time_sec": np.round(dwell_time_sec, 1),
            "intended_capacity": DEFAULT_INTENDED_CAPACITY,
            "passenger_count": passenger_count,
        }
    )

    missing_idx = rng.choice(df.index, size=max(1, int(len(df) * 0.01)), replace=False)
    df.loc[missing_idx, "hub_score"] = np.nan
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["timestamp", "route_id", "stop_sequence"]).drop_duplicates().copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["day_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["day_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["dist_remaining_ratio"] = np.clip(1.0 - out["stop_progress"], 0.0, 1.0)
    out["is_hub_stop"] = (out["hub_score"].fillna(0.0) >= 0.75).astype(int)

    grp = out.groupby(["route_id", "stop_id"], sort=False)
    out["prev_stop_occupancy"] = grp["passenger_count"].shift(1)
    out["route_stop_hist_occ"] = grp["passenger_count"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    out["occupancy_ratio_prev"] = out["prev_stop_occupancy"] / out["intended_capacity"].clip(lower=1)
    out["overcapacity_flag_prev"] = (out["occupancy_ratio_prev"] >= 1.0).astype(float)
    return out


def chronological_split(df: pd.DataFrame):
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return ordered.iloc[:train_end], ordered.iloc[train_end:val_end], ordered.iloc[val_end:]


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, capacities: np.ndarray, peak_mask: np.ndarray) -> dict:
    preds = np.maximum(0.0, y_pred)
    mae = float(mean_absolute_error(y_true, preds))
    rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
    r2 = float(r2_score(y_true, preds))

    y_cls = [classify_crowd_v2(v, c) for v, c in zip(y_true, capacities)]
    p_cls = [classify_crowd_v2(v, c) for v, c in zip(preds, capacities)]

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_cls, p_cls, labels=list(CROWD_TIERS), zero_division=0
    )
    per_class = {
        tier: {"precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f), 3)}
        for tier, p, r, f in zip(CROWD_TIERS, prec, rec, f1)
    }

    over_true = y_true >= capacities
    over_pred = preds >= capacities
    over_recall = float(np.sum(over_true & over_pred) / max(1, np.sum(over_true)))

    peak_mae = float(mean_absolute_error(y_true[peak_mask], preds[peak_mask])) if np.any(peak_mask) else None

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2_Score": round(r2, 4),
        "Crowd_Classification_Accuracy": round(float(accuracy_score(y_cls, p_cls)) * 100, 2),
        "Macro_F1": round(float(f1_score(y_cls, p_cls, labels=list(CROWD_TIERS), average="macro", zero_division=0)), 4),
        "Peak_Hour_MAE": round(peak_mae, 3) if peak_mae is not None else None,
        "Overcapacity_Detection_Recall": round(over_recall, 4),
        "Footboard_Detection_Recall": None,  # Unavailable without labeled footboard ground truth.
        "Per_Class_Metrics": per_class,
        "Confusion_Matrix_Labels": list(CROWD_TIERS),
        "Confusion_Matrix": confusion_matrix(y_cls, p_cls, labels=list(CROWD_TIERS)).tolist(),
    }


def train_and_evaluate() -> None:
    raw_df = build_training_dataset(sample_size=45000)
    df = add_features(raw_df)
    train_df, val_df, test_df = chronological_split(df)

    numeric_cols = [
        "route_count",
        "hub_score",
        "stop_sequence",
        "stop_progress",
        "dist_remaining_ratio",
        "is_hub_stop",
        "day_of_week",
        "is_weekend",
        "hour",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "headway_mins",
        "bus_delay_mins",
        "dwell_time_sec",
        "intended_capacity",
        "prev_stop_occupancy",
        "route_stop_hist_occ",
        "occupancy_ratio_prev",
        "overcapacity_flag_prev",
    ]
    categorical_cols = ["route_id", "stop_id"]
    feature_cols = numeric_cols + categorical_cols

    candidates: dict[str, object] = {
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=14, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=150, max_depth=7, learning_rate=0.08, random_state=42, n_jobs=-1),
    }
    if HAS_LIGHTGBM:
        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=150, learning_rate=0.08, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1
        )

    results = {}
    pipelines = {}
    best_name = None
    best_val_mae = float("inf")

    for name, est in candidates.items():
        prep = build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline([("preprocess", prep), ("model", est)])
        pipe.fit(train_df[feature_cols], train_df["passenger_count"])

        val_pred = np.maximum(0.0, pipe.predict(val_df[feature_cols]))
        val_mae = float(mean_absolute_error(val_df["passenger_count"], val_pred))

        test_pred = pipe.predict(test_df[feature_cols])
        metrics = evaluate_predictions(
            test_df["passenger_count"].to_numpy(),
            test_pred,
            test_df["intended_capacity"].to_numpy(),
            test_df["is_peak_hour"].to_numpy() == 1,
        )
        metrics["Val_MAE"] = round(val_mae, 3)
        results[name] = metrics
        pipelines[name] = pipe

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_name = name

    best_pipeline = pipelines[best_name]
    joblib.dump(
        {
            "model": best_pipeline,  # Preserves existing key while bundling preprocessor + estimator.
            "features": feature_cols,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "bus_capacity": DEFAULT_INTENDED_CAPACITY,
            "capacity_config": {
                "seating_capacity": DEFAULT_SEATING_CAPACITY,
                "standing_capacity": DEFAULT_STANDING_CAPACITY,
                "intended_total_capacity": DEFAULT_INTENDED_CAPACITY,
                "verified": False,
                "source": "prototype_assumption",
            },
            "data_source": DATA_SOURCE_LABEL,
            "crowd_tiers": list(CROWD_TIERS),
        },
        MODEL_PATH,
    )

    metrics_payload = {
        "best_model": best_name,
        "data_source": DATA_SOURCE_LABEL,
        "is_verified_real_world": False,
        "split_strategy": "chronological_70_15_15",
        "bus_capacity": DEFAULT_INTENDED_CAPACITY,
        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "testing_samples": len(test_df),
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate()