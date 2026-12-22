import sqlite3
from datetime import datetime
from typing import Callable, Optional
import numpy as np

from .journey_models import CrowdCategory, DataFreshness

BUS_CAPACITY = 60


def classify_crowd_category(passengers: Optional[int]) -> CrowdCategory:
    if passengers is None:
        return CrowdCategory.UNKNOWN
    pct = (passengers / BUS_CAPACITY) * 100.0
    if pct >= 75.0:
        return CrowdCategory.HIGH
    if pct >= 45.0:
        return CrowdCategory.MODERATE
    return CrowdCategory.LOW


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
    """
    Evaluate current and boarding-time occupancy for a bus leg.
    Blends ML predictions with live crowdsourced reports when present.
    Never suppresses HIGH-crowd buses; returns CROWD DATA UNAVAILABLE if inputs are missing.
    """
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not board_stop:
        return {
            "current_occupancy": None,
            "predicted_occupancy": None,
            "occupancy_pct": None,
            "crowd_level": CrowdCategory.UNKNOWN,
            "crowd_label_text": "CROWD DATA UNAVAILABLE",
            "crowd_source": DataFreshness.UNKNOWN,
            "prediction_timestamp": now_iso,
            "confidence": None,
            "high_crowd_warning": None,
        }

    rc = float(board_stop.get("route_count") or 5)
    hs = float(board_stop.get("hub_score") or 0.3)

    try:
        preds = predict_fn(
            [
                {"route_count": rc, "hub_score": hs, "stop_progress": 0.32},
                {"route_count": rc, "hub_score": hs, "stop_progress": 0.42},
            ],
            day_of_week,
            boarding_hour,
        )
        curr_base = int(np.clip(preds[0], 4, BUS_CAPACITY))
        board_base = int(np.clip(preds[1], 4, BUS_CAPACITY))
    except Exception:
        return {
            "current_occupancy": None,
            "predicted_occupancy": None,
            "occupancy_pct": None,
            "crowd_level": CrowdCategory.UNKNOWN,
            "crowd_label_text": "CROWD DATA UNAVAILABLE",
            "crowd_source": DataFreshness.UNKNOWN,
            "prediction_timestamp": now_iso,
            "confidence": None,
            "high_crowd_warning": None,
        }

    fb_count = 0
    avg_fb_pax = 0.0
    try:
        fb = conn.execute(
            """
            SELECT COUNT(*) AS cnt, AVG(reported_passengers) AS avg_pax
            FROM crowd_feedback
            WHERE route_id = ? AND day_of_week = ? AND hour = ?
            """,
            (str(route_id), day_of_week, boarding_hour),
        ).fetchone()
        if fb and fb["cnt"]:
            fb_count = int(fb["cnt"])
            avg_fb_pax = float(fb["avg_pax"])
    except Exception:
        fb_count = 0

    if fb_count > 0:
        curr_pax = int(np.clip(round(0.55 * curr_base + 0.45 * avg_fb_pax), 4, BUS_CAPACITY))
        board_pax = int(np.clip(round(0.55 * board_base + 0.45 * avg_fb_pax), 4, BUS_CAPACITY))
        crowd_source = DataFreshness.LIVE
        confidence = round(min(0.98, (0.94 if model_loaded else 0.84) + min(0.04, fb_count * 0.01)), 2)
    else:
        curr_pax = curr_base
        board_pax = board_base
        crowd_source = DataFreshness.ESTIMATED
        confidence = 0.92 if model_loaded else 0.78

    occ_pct = round((board_pax / BUS_CAPACITY) * 100)
    category = classify_crowd_category(board_pax)

    warning_msg = None
    if category == CrowdCategory.HIGH:
        warning_msg = (
            f"High crowd expected ({board_pax}/{BUS_CAPACITY} passengers, {occ_pct}% full) — "
            "standing room likely, bus remains operational."
        )

    return {
        "current_occupancy": curr_pax,
        "predicted_occupancy": board_pax,
        "occupancy_pct": occ_pct,
        "crowd_level": category,
        "crowd_label_text": f"{category.value} ({board_pax}/{BUS_CAPACITY})",
        "crowd_source": crowd_source,
        "prediction_timestamp": now_iso,
        "confidence": confidence,
        "high_crowd_warning": warning_msg,
    }