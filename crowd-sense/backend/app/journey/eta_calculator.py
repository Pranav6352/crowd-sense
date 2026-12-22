import time
import sqlite3
from datetime import datetime
from typing import Optional

from .journey_models import DataFreshness
from .transfer_validator import haversine_meters

MAX_ACTIVE_WINDOW_SECS = 7200  # 2 hours (120 minutes)


def parse_clock_to_seconds(t_str: Optional[str]) -> Optional[int]:
    if not t_str or not isinstance(t_str, str):
        return None
    cleaned = t_str.strip()
    if cleaned.lower() == "now":
        now = datetime.now()
        return now.hour * 3600 + now.minute * 60 + now.second
    parts = cleaned.split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) > 2 else 0
        if not (0 <= hh <= 30 and 0 <= mm <= 59):
            return None
        return hh * 3600 + mm * 60 + ss
    except ValueError:
        return None


def seconds_to_clock(total_secs: int) -> str:
    day_secs = total_secs % 86400
    hh = day_secs // 3600
    mm = (day_secs % 3600) // 60
    return f"{hh:02d}:{mm:02d}"


def check_live_gps_for_route(conn: sqlite3.Connection, route_id: str) -> int:
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM live_bus_gps WHERE route_id = ? AND updated_at >= ?",
            (str(route_id), time.time() - 300),
        ).fetchone()
        return int(row["cnt"]) if row and row["cnt"] else 0
    except Exception:
        return 0


def _segment_distance_km(segment_stops: list[dict]) -> float:
    if len(segment_stops) < 2:
        return 0.0
    total_m = 0
    prev = None
    for st in segment_stops:
        if st.get("lat") is not None and st.get("lon") is not None:
            if prev is not None:
                total_m += haversine_meters(
                    float(prev["lat"]), float(prev["lon"]), float(st["lat"]), float(st["lon"])
                )
            prev = st
    return total_m / 1000.0


def compute_leg_timing(
    conn: sqlite3.Connection,
    route_id: str,
    board_stop_id: str,
    segment_stops: list[dict],
    ref_seconds: int,
    is_now: bool,
    crowd_level: str,
    fallback_offset_idx: int = 0,
) -> dict:
    """
    Classify bus departures into:
    - within_2_hours=True: Arriving within 120 minutes (included in active bus list).
    - within_2_hours=False: Next bus arrives more than 2 hours later (excluded from
      active bus list; only its next arrival clock time is shown separately).
    """
    live_count = check_live_gps_for_route(conn, route_id) if is_now else 0

    rows = conn.execute(
        """
        SELECT arrival_time
        FROM stop_times
        WHERE stop_id = ? AND trip_id IN (SELECT trip_id FROM trips WHERE route_id = ?)
          AND arrival_time IS NOT NULL
        LIMIT 250
        """,
        (str(board_stop_id), str(route_id)),
    ).fetchall()

    within_2h_diffs: list[int] = []
    beyond_2h_diffs: list[int] = []
    window_minutes: set[int] = set()
    all_day_minutes: set[int] = set()

    for r in rows:
        arr_sec = parse_clock_to_seconds(r["arrival_time"])
        if arr_sec is not None:
            all_day_minutes.add((arr_sec % 86400) // 60)
            signed_diff = arr_sec - ref_seconds
            if abs(signed_diff) <= 3600:
                window_minutes.add((arr_sec % 86400) // 60)

            diff = signed_diff if signed_diff >= 0 else signed_diff + 86400
            if 60 <= diff <= MAX_ACTIVE_WINDOW_SECS:
                within_2h_diffs.append(diff)
            elif diff > MAX_ACTIVE_WINDOW_SECS:
                beyond_2h_diffs.append(diff)

    if len(window_minutes) >= 2:
        frequency_mins = max(4, min(30, round(120.0 / len(window_minutes))))
    elif len(all_day_minutes) >= 2:
        frequency_mins = max(5, min(30, round(960.0 / len(all_day_minutes))))
    else:
        frequency_mins = 8 + (abs(hash(f"{route_id}_{fallback_offset_idx}")) % 4) * 3

    is_high_freq = frequency_mins <= 15
    frequency_label = (
        f"Frequent • Every ~{frequency_mins} min"
        if is_high_freq
        else f"Every ~{frequency_mins} min"
    )

    dwell_mins = 2 if crowd_level == "HIGH" else (1 if crowd_level == "MODERATE" else 0)

    if within_2h_diffs:
        base_eta_mins = max(1, round(min(within_2h_diffs) / 60))
        arrival_eta_mins = base_eta_mins + dwell_mins
        within_2_hours = arrival_eta_mins <= 120
        eta_source = DataFreshness.LIVE if live_count > 0 else DataFreshness.SCHEDULED
    elif beyond_2h_diffs:
        # Scheduled bus exists in GTFS, but next arrival is > 2 hours in the future
        next_diff = min(beyond_2h_diffs)
        arrival_eta_mins = max(121, round(next_diff / 60))
        within_2_hours = False
        eta_source = DataFreshness.SCHEDULED
    else:
        # No explicit arrival_time in GTFS: active during city operating window (06:00-22:30)
        day_sec = ref_seconds % 86400
        if 21600 <= day_sec <= 81000:
            minute_of_hour = (ref_seconds % 3600) // 60
            base_eta_mins = max(2, frequency_mins - (minute_of_hour % frequency_mins))
            arrival_eta_mins = base_eta_mins + dwell_mins
            within_2_hours = True
            eta_source = DataFreshness.LIVE if live_count > 0 else DataFreshness.ESTIMATED
        else:
            # Late night after 22:30 or early morning before 06:00 -> next service at 06:00
            secs_to_6am = (21600 - day_sec) if day_sec < 21600 else (86400 - day_sec + 21600)
            arrival_eta_mins = max(1, round(secs_to_6am / 60))
            within_2_hours = secs_to_6am <= MAX_ACTIVE_WINDOW_SECS
            eta_source = DataFreshness.SCHEDULED

    stops_count = max(1, len(segment_stops) - 1)
    route_km = _segment_distance_km(segment_stops)

    estimated_ride_mins = max(4, round(max(stops_count * 1.8, route_km * 2.7)))
    min_realistic_mins = max(3, round(max(stops_count * 1.1, route_km * 1.6)))
    max_realistic_mins = max(16, round(max(stops_count * 2.6, route_km * 3.8)) + 6)

    t0 = parse_clock_to_seconds(segment_stops[0].get("arrival_time")) if segment_stops else None
    t1 = parse_clock_to_seconds(segment_stops[-1].get("arrival_time")) if segment_stops else None

    if t0 is not None and t1 is not None and t1 > t0:
        gtfs_mins = round((t1 - t0) / 60)
        if min_realistic_mins <= gtfs_mins <= max_realistic_mins:
            travel_mins = gtfs_mins
        else:
            travel_mins = estimated_ride_mins
    else:
        travel_mins = estimated_ride_mins

    dep_secs = ref_seconds + arrival_eta_mins * 60
    arr_secs = dep_secs + travel_mins * 60

    return {
        "within_2_hours": within_2_hours,
        "arrival_eta_mins": arrival_eta_mins,
        "departure_clock": seconds_to_clock(dep_secs),
        "arrival_clock": seconds_to_clock(arr_secs),
        "departure_secs": dep_secs,
        "arrival_secs": arr_secs,
        "travel_duration_mins": travel_mins,
        "frequency_mins": frequency_mins,
        "frequency_label": frequency_label,
        "is_high_frequency": is_high_freq,
        "eta_source": eta_source,
        "live_vehicles_count": live_count,
    }