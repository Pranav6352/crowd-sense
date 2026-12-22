import logging
import sqlite3
from datetime import datetime
from typing import Callable, Optional

import numpy as np

from .journey_models import CrowdCategory, DataFreshness

logger = logging.getLogger(__name__)
BUS_CAPACITY = 60


def classify_crowd_category(passengers: Optional[int]) -> CrowdCategory:
    if passengers is None:
        return CrowdCategory.UNKNOWN
    pct = passengers / BUS_CAPACITY * 100.0
    if pct >= 75.0:
        return CrowdCategory.HIGH
    if pct >= 45.0:
        return CrowdCategory.MODERATE
    return CrowdCategory.LOW


def _unavailable(timestamp: str) -> dict:
    return {
        "current_occupancy": None,
        "predicted_occupancy": None,
        "occupancy_pct": None,
        "peak_occupancy": None,
        "peak_occupancy_pct": None,
        "crowd_level": CrowdCategory.UNKNOWN,
        "crowd_label_text": "CROWD DATA UNAVAILABLE",
        "crowd_source": DataFreshness.UNKNOWN,
        "prediction_timestamp": timestamp,
        "confidence": None,
        "high_crowd_warning": None,
        "stop_predictions": [],
    }


def _feedback_by_stop(
    conn: sqlite3.Connection,
    route_id: str,
    stop_ids: list[str],
    day_of_week: int,
    hour: int,
) -> dict[str, float]:
    """Historical reports only affect the same route and physical stop."""
    ids = list(dict.fromkeys(stop_ids))
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    try:
        rows = conn.execute(
            f"""
            SELECT CAST(stop_id AS TEXT) AS stop_id,
                   AVG(reported_passengers) AS avg_pax
            FROM crowd_feedback
            WHERE route_id = ? AND day_of_week = ? AND hour = ?
              AND CAST(stop_id AS TEXT) IN ({placeholders})
            GROUP BY stop_id
            """,
            (str(route_id), day_of_week, hour, *ids),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        # The table may not exist until the first passenger report.
        if "no such table" not in str(exc).lower():
            logger.warning("Could not read crowd feedback: %s", exc)
        return {}
    feedback = {}
    for row in rows:
        if row["avg_pax"] is not None and np.isfinite(row["avg_pax"]):
            feedback[str(row["stop_id"])] = float(row["avg_pax"])
    return feedback


def evaluate_leg_crowd(
    conn: sqlite3.Connection,
    predict_fn: Callable[[list[dict], int, int], list[int]],
    model_loaded: bool,
    route_id: str,
    board_stop: dict,
    segment_stops: list[dict],
    day_of_week: int,
    boarding_hour: int,
) -> dict:
    """Predict a leg's boarding and peak crowd from actual trip positions.

    The existing model uses numeric stop features, not route IDs. Different
    routes can therefore have equal estimates when their features are equal.
    Historical feedback is not evidence of a live passenger count.
    """
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not board_stop or not segment_stops:
        return _unavailable(now_iso)

    try:
        if str(segment_stops[0]["stop_id"]) != str(board_stop["stop_id"]):
            raise ValueError("Boarding stop does not match the segment start")
        items = []
        for stop in segment_stops:
            progress = float(stop["stop_progress"])
            if not 0.0 <= progress <= 1.0:
                raise ValueError("Trip progress must be between zero and one")
            items.append({
                "route_count": stop.get("route_count"),
                "hub_score": stop.get("hub_score"),
                "stop_progress": progress,
            })

        # One inference batch for every stop on this exact route segment.
        predictions = np.asarray(predict_fn(items, day_of_week, boarding_hour), dtype=float)
        if predictions.shape != (len(items),) or not np.all(np.isfinite(predictions)):
            raise ValueError("Missing or invalid stop predictions")
    except Exception:
        logger.exception("Could not estimate crowd for route %s", route_id)
        return _unavailable(now_iso)

    feedback = _feedback_by_stop(
        conn, route_id, [str(s["stop_id"]) for s in segment_stops],
        day_of_week, boarding_hour,
    )
    stop_predictions = []
    for stop, base in zip(segment_stops, predictions):
        report = feedback.get(str(stop["stop_id"]))
        estimate = base if report is None else 0.55 * base + 0.45 * report
        passengers = int(np.clip(round(float(estimate)), 4, BUS_CAPACITY))
        stop_predictions.append({
            "predicted_passengers": passengers,
            "occupancy_pct": round(passengers / BUS_CAPACITY * 100),
            "crowd_level": classify_crowd_category(passengers),
        })

    board = stop_predictions[0]
    peak = max(stop_predictions, key=lambda p: p["predicted_passengers"])
    warning_msg = None
    if peak["crowd_level"] == CrowdCategory.HIGH:
        warning_msg = (
            f"High crowd estimated during this ride "
            f"({peak['predicted_passengers']}/{BUS_CAPACITY} passengers, "
            f"{peak['occupancy_pct']}% full). Standing may be necessary."
        )

    return {
        # No current passenger count is measured, even if the model is loaded.
        "current_occupancy": None,
        "predicted_occupancy": board["predicted_passengers"],
        "occupancy_pct": board["occupancy_pct"],
        "peak_occupancy": peak["predicted_passengers"],
        "peak_occupancy_pct": peak["occupancy_pct"],
        "crowd_level": board["crowd_level"],
        "crowd_label_text": f"{board['crowd_level'].value} ({board['predicted_passengers']}/{BUS_CAPACITY})",
        "crowd_source": DataFreshness.ESTIMATED,
        "prediction_timestamp": now_iso,
        # Neither the synthetic model nor the feedback has calibrated confidence.
        "confidence": None,
        "high_crowd_warning": warning_msg,
        "stop_predictions": stop_predictions,
    }
