import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from .journey_models import (
    ComparisonTile,
    CrowdCategory,
    JourneyOption,
    LaterBusInfo,
)

MAX_ACTIVE_ETA_MINS = 120
MAX_TRAVEL_MINS = 180
MAX_OPTIONS = 20


def get_runtime_dir() -> Path:
    """Keep runtime SQLite logs outside Google Drive / OneDrive sync folders."""
    override = os.environ.get("CROWD_SENSE_RUNTIME_DIR")
    if override:
        base = Path(override)
    else:
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) / "CrowdSense" if local_app else Path.home() / ".crowd_sense"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_ops_db_path() -> Path:
    return get_runtime_dir() / "ops_telemetry.db"


def get_ops_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_ops_db_path()), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 3000;")
    return conn


def init_ops_db() -> None:
    try:
        conn = get_ops_conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS system_anomalies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    rule_code TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    route_summary TEXT,
                    detail TEXT NOT NULL,
                    action_taken TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ran_at TEXT NOT NULL,
                    advisor_mode TEXT NOT NULL,
                    probes_passed INTEGER NOT NULL,
                    probes_total INTEGER NOT NULL,
                    anomalies_seen INTEGER NOT NULL,
                    summary_json TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def record_anomaly(
    endpoint: str,
    rule_code: str,
    severity: str,
    detail: str,
    action_taken: str,
    route_summary: Optional[str] = None,
) -> None:
    try:
        init_ops_db()
        conn = get_ops_conn()
        try:
            conn.execute(
                """
                INSERT INTO system_anomalies
                    (created_at, endpoint, rule_code, severity, route_summary, detail, action_taken)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    endpoint,
                    rule_code,
                    severity,
                    route_summary,
                    detail,
                    action_taken,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def get_recent_anomalies(limit: int = 30) -> list[dict]:
    try:
        init_ops_db()
        conn = get_ops_conn()
        try:
            rows = conn.execute(
                """
                SELECT id, created_at, endpoint, rule_code, severity, route_summary, detail, action_taken
                FROM system_anomalies
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
    except Exception:
        return []


def clear_anomalies() -> int:
    try:
        init_ops_db()
        conn = get_ops_conn()
        try:
            cur = conn.execute("DELETE FROM system_anomalies")
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()
    except Exception:
        return 0


def save_agent_run(
    advisor_mode: str,
    probes_passed: int,
    probes_total: int,
    anomalies_seen: int,
    summary: dict,
) -> None:
    try:
        init_ops_db()
        conn = get_ops_conn()
        try:
            conn.execute(
                """
                INSERT INTO agent_runs
                    (ran_at, advisor_mode, probes_passed, probes_total, anomalies_seen, summary_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    advisor_mode,
                    probes_passed,
                    probes_total,
                    anomalies_seen,
                    json.dumps(summary),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def get_last_agent_run() -> Optional[dict]:
    try:
        init_ops_db()
        conn = get_ops_conn()
        try:
            row = conn.execute(
                "SELECT * FROM agent_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            out = dict(row)
            out["summary"] = json.loads(out.pop("summary_json", "{}"))
            return out
        finally:
            conn.close()
    except Exception:
        return None


def _crowd_text(c: CrowdCategory) -> str:
    if c == CrowdCategory.LOW:
        return "Low crowd"
    if c == CrowdCategory.MODERATE:
        return "Moderate crowd"
    if c == CrowdCategory.HIGH:
        return "High crowd"
    return "Crowd N/A"


def enforce_journey_invariants(
    options: list[JourneyOption],
    later_buses: list[LaterBusInfo],
    summary_tiles: list[ComparisonTile],
    endpoint: str = "/api/journey/plan",
) -> tuple[list[JourneyOption], list[LaterBusInfo], list[ComparisonTile], dict[str, int], int]:
    """
    Deterministic output contract check (~1 ms, zero LLM cost):
    - Direct routes (0 interchanges) cannot have transfer waiting time or interchanges.
    - Travel time must strictly equal sum(leg.travel_duration_mins).
    - Active options must satisfy ETA <= 120 mins and travel <= 180 mins.
    - Missing occupancy never masquerades as LOW crowd.
    - Deduplicates routes and caps results at 20.
    """
    fixes_applied = 0
    clean_options: list[JourneyOption] = []
    quarantined_later = list(later_buses)
    seen_ids: set[str] = set()
    seen_summaries: set[str] = set()

    for opt in options:
        corridor_key = (
    opt.route_summary,
    tuple(
        (lg.route_id, lg.board_stop_id, lg.drop_stop_id, lg.stops_count)
        for lg in opt.legs
    ),
)
        
        if opt.journey_id in seen_ids or opt.route_summary in seen_summaries:
            record_anomaly(
                endpoint,
                "DUPLICATE_ROUTE",
                "WARN",
                f"Duplicate journey card detected for {opt.route_summary}.",
                "Deduplicated from active list",
                opt.route_summary,
            )
            fixes_applied += 1
            continue

        # 1. Direct route wait invariant
        if opt.interchanges_count == 0 and (opt.total_waiting_mins != 0 or opt.interchanges):
            record_anomaly(
                endpoint,
                "DIRECT_ROUTE_WAIT_LEAK",
                "ERROR",
                f"Direct route {opt.route_summary} had total_waiting_mins={opt.total_waiting_mins} "
                f"and {len(opt.interchanges)} interchanges.",
                "Forced total_waiting_mins=0 and cleared interchanges",
                opt.route_summary,
            )
            opt.total_waiting_mins = 0
            opt.interchanges = []
            fixes_applied += 1

        # 2. Missing crowd data invariant
        for lg in opt.legs:
            if lg.predicted_occupancy is None and lg.crowd_level != CrowdCategory.UNKNOWN:
                record_anomaly(
                    endpoint,
                    "MISSING_CROWD_ASSUMED",
                    "WARN",
                    f"Leg {lg.route_number} lacked occupancy but was labeled {lg.crowd_level.value}.",
                    "Reset to UNKNOWN (CROWD DATA UNAVAILABLE)",
                    opt.route_summary,
                )
                lg.crowd_level = CrowdCategory.UNKNOWN
                lg.crowd_label_text = "CROWD DATA UNAVAILABLE"
                fixes_applied += 1

        # 3. Travel time sum invariant (exclude waiting time from travel total)
        ride_sum = (
            max(1, sum(lg.travel_duration_mins for lg in opt.legs))
            if opt.legs
            else opt.total_duration_mins
        )
        if opt.total_duration_mins != ride_sum:
            record_anomaly(
                endpoint,
                "TRAVEL_MATH_MISMATCH",
                "ERROR",
                f"{opt.route_summary} reported total_duration_mins={opt.total_duration_mins}, "
                f"but leg rides sum to {ride_sum} mins.",
                f"Corrected total_duration_mins to {ride_sum}",
                opt.route_summary,
            )
            opt.total_duration_mins = ride_sum
            fixes_applied += 1

        # 4. 3-hour travel cap invariant
        if opt.total_duration_mins > MAX_TRAVEL_MINS:
            record_anomaly(
                endpoint,
                "OVER_3H_TRAVEL_DROPPED",
                "WARN",
                f"{opt.route_summary} exceeded 180 min travel ({opt.total_duration_mins} min).",
                "Dropped from active options",
                opt.route_summary,
            )
            fixes_applied += 1
            continue

        # 5. 2-hour active arrival window invariant
        if opt.first_bus_eta_mins > MAX_ACTIVE_ETA_MINS:
            record_anomaly(
                endpoint,
                "OVER_2H_ETA_QUARANTINED",
                "WARN",
                f"{opt.route_summary} had first_bus_eta_mins={opt.first_bus_eta_mins} (>120 min).",
                "Moved to later_buses (arrival clock only)",
                opt.route_summary,
            )
            first_leg = opt.legs[0] if opt.legs else None
            last_leg = opt.legs[-1] if opt.legs else None
            quarantined_later.append(
                LaterBusInfo(
                    route_id=first_leg.route_id if first_leg else opt.journey_id,
                    route_number=first_leg.route_number if first_leg else opt.route_summary,
                    route_name=first_leg.route_name if first_leg else opt.route_summary,
                    route_summary=opt.route_summary,
                    board_stop_name=first_leg.board_stop_name if first_leg else "",
                    drop_stop_name=last_leg.drop_stop_name if last_leg else "",
                    next_arrival_clock=first_leg.departure_clock if first_leg else opt.departure_clock,
                    is_direct=opt.is_direct,
                    interchanges_count=opt.interchanges_count,
                )
            )
            fixes_applied += 1
            continue

        seen_ids.add(opt.journey_id)
        seen_summaries.add(corridor_key)
        clean_options.append(opt)

    if len(clean_options) > MAX_OPTIONS:
        clean_options = clean_options[:MAX_OPTIONS]
        fixes_applied += 1

    # Reconcile summary tiles against sanitized options
    valid_map = {o.journey_id: o for o in clean_options}
    repaired_tiles: list[ComparisonTile] = []
    for tile in summary_tiles:
        if tile.journey_id and tile.journey_id in valid_map:
            o = valid_map[tile.journey_id]
            repaired_tiles.append(
                ComparisonTile(
                    mode=tile.mode,
                    title=tile.title,
                    journey_id=o.journey_id,
                    duration_mins=o.total_duration_mins,
                    arrival_eta_mins=o.first_bus_eta_mins,
                    crowd_text=_crowd_text(o.overall_crowd_level),
                    route_summary=o.route_summary,
                    interchanges_count=o.interchanges_count,
                )
            )
        elif clean_options:
            if tile.mode == "fastest":
                pick = min(clean_options, key=lambda o: (o.total_duration_mins, o.first_bus_eta_mins))
            elif tile.mode == "comfort":
                pick = min(
                    clean_options,
                    key=lambda o: (
                        o.peak_occupancy_pct if o.peak_occupancy_pct is not None else 55,
                        o.total_duration_mins,
                    ),
                )
            else:
                pick = max(clean_options, key=lambda o: o.scores.get("balanced", 0.0))
            repaired_tiles.append(
                ComparisonTile(
                    mode=tile.mode,
                    title=tile.title,
                    journey_id=pick.journey_id,
                    duration_mins=pick.total_duration_mins,
                    arrival_eta_mins=pick.first_bus_eta_mins,
                    crowd_text=_crowd_text(pick.overall_crowd_level),
                    route_summary=pick.route_summary,
                    interchanges_count=pick.interchanges_count,
                )
            )
        else:
            repaired_tiles.append(
                ComparisonTile(mode=tile.mode, title=tile.title, crowd_text="No routes")
            )

    crowd_counts = {
        "LOW": sum(1 for o in clean_options if o.overall_crowd_level.value == "LOW"),
        "MODERATE": sum(1 for o in clean_options if o.overall_crowd_level.value == "MODERATE"),
        "HIGH": sum(1 for o in clean_options if o.overall_crowd_level.value == "HIGH"),
        "UNKNOWN": sum(1 for o in clean_options if o.overall_crowd_level.value == "UNKNOWN"),
    }

    return clean_options, quarantined_later[:12], repaired_tiles, crowd_counts, fixes_applied