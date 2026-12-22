import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.journey.journey_models import JourneyPlanRequest
from app.journey.sanity_guard import (
    get_ops_db_path,
    get_recent_anomalies,
    record_anomaly,
    save_agent_run,
)

PROBE_CORRIDORS = [
    ("Secunderabad", "Mehdipatnam"),
    ("Malkajgiri", "Afzalgunj"),
    ("Malkajgiri", "Hitech City"),
    ("Uppal", "Kukatpally"),
    ("Rathifile", "Afzalgunj"),
]


def _detect_sync_label(path_str: str) -> str:
    lower = path_str.replace("/", "\\").lower()
    if "google drive" in lower or "my drive" in lower or lower.startswith("g:\\"):
        return "Google Drive"
    if "onedrive" in lower:
        return "OneDrive"
    return "Local disk"


def inspect_storage_environment(gtfs_db_path: Path) -> dict:
    cwd_str = str(Path.cwd().resolve())
    db_str = str(Path(gtfs_db_path).resolve()) if gtfs_db_path else ""
    ops_db_str = str(get_ops_db_path().resolve())

    ops_location = _detect_sync_label(ops_db_str)
    warnings: list[str] = []
    if ops_location != "Local disk":
        warnings.append(
            f"ops_telemetry.db is currently inside {ops_location}. "
            "Set CROWD_SENSE_RUNTIME_DIR to a local folder when convenient."
        )

    return {
        "project_dir": cwd_str,
        "code_sync_provider": _detect_sync_label(cwd_str),
        "gtfs_db_path": db_str,
        "ops_db_path": ops_db_str,
        "ops_db_isolated": ops_location == "Local disk",
        "warnings": warnings,
    }


def check_crowd_report_drift(conn: sqlite3.Connection) -> list[dict]:
    alerts: list[dict] = []
    try:
        rows = conn.execute(
            """
            SELECT route_id, day_of_week, hour, COUNT(*) AS cnt
            FROM crowd_feedback
            GROUP BY route_id, day_of_week, hour
            HAVING COUNT(*) >= 10
            ORDER BY cnt DESC
            LIMIT 10
            """
        ).fetchall()
        for r in rows:
            alerts.append(
                {
                    "route_id": str(r["route_id"]),
                    "day_of_week": int(r["day_of_week"]),
                    "hour": int(r["hour"]),
                    "report_count": int(r["cnt"]),
                    "note": f"High burst ({r['cnt']} reports) — verify against duplicate/spam taps.",
                }
            )
    except Exception:
        pass
    return alerts


def _run_deterministic_advisor(
    probes: list[dict],
    anomalies: list[dict],
    drift_alerts: list[dict],
    storage: dict,
) -> dict:
    issues: list[str] = []
    actions: list[str] = []

    failed_probes = [p for p in probes if not p["passed"]]
    slow_probes = [p for p in probes if p["latency_ms"] > 2500]

    if failed_probes:
        names = ", ".join(f"{p['src']} -> {p['dst']}" for p in failed_probes)
        issues.append(f"{len(failed_probes)} corridor probe(s) failed or returned no routes: {names}.")
        actions.append("Check stop_name matching in route_engine.py and verify those stops exist in GTFS.")

    if slow_probes:
        names = ", ".join(f"{p['src']} -> {p['dst']} ({p['latency_ms']} ms)" for p in slow_probes)
        issues.append(f"Slow journey queries detected: {names}.")
        actions.append("Add SQLite indexes on stop_times(stop_id, trip_id) and trips(route_id).")

    if anomalies:
        top_codes: dict[str, int] = {}
        for a in anomalies[:20]:
            top_codes[a["rule_code"]] = top_codes.get(a["rule_code"], 0) + 1
        top_summary = ", ".join(f"{k} x{v}" for k, v in top_codes.items())
        issues.append(f"Sanity guard auto-fixed recent anomalies: {top_summary}.")
        actions.append("Inspect the anomalies list below before changing routing logic.")

    if drift_alerts:
        issues.append(f"{len(drift_alerts)} route/hour bucket(s) show high crowd-report volume.")
        actions.append("Consider adding per-client rate limiting on POST /api/feedback.")

    if storage.get("warnings"):
        issues.extend(storage["warnings"])
        actions.append("Keep ops_telemetry.db pointed at a local SSD directory.")

    if not issues:
        return {
            "mode": "deterministic_rules",
            "headline": "All checks look healthy",
            "explanation": (
                f"All {len(probes)} Hyderabad corridor probes passed within the 2-hr ETA and "
                "3-hr travel limits, with zero pending invariant issues."
            ),
            "suggested_actions": ["No code changes needed right now."],
        }

    return {
        "mode": "deterministic_rules",
        "headline": f"{len(issues)} item(s) flagged for review",
        "explanation": " ".join(issues),
        "suggested_actions": actions,
    }


def _try_gemini_advisor(
    probes: list[dict],
    anomalies: list[dict],
    drift_alerts: list[dict],
    storage: dict,
) -> Optional[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_id = os.environ.get("GEMINI_OPS_MODEL", "").strip()
    if not api_key or not model_id:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        snapshot = {
            "probes": probes,
            "recent_anomalies": anomalies[:10],
            "drift_alerts": drift_alerts[:5],
            "storage": storage,
        }
        prompt = (
            "You are a read-only AIOps diagnostic advisor for a Hyderabad TGSRTC bus crowd app. "
            "Given this JSON snapshot, respond with strictly valid JSON containing keys: "
            "headline (string, max 10 words), explanation (string, max 2 sentences), "
            "suggested_actions (array of max 3 short actionable strings). "
            "Do not invent ETAs, route numbers, or issues not present in the snapshot.\n\n"
            f"SNAPSHOT:\n{json.dumps(snapshot)}"
        )
        resp = client.models.generate_content(model=model_id, contents=prompt)
        raw = (resp.text or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "headline" in parsed and "explanation" in parsed:
            return {
                "mode": f"gemini ({model_id})",
                "headline": str(parsed["headline"]),
                "explanation": str(parsed["explanation"]),
                "suggested_actions": [str(x) for x in parsed.get("suggested_actions", [])][:3],
            }
    except Exception:
        return None
    return None


def run_ops_agent(gtfs_db_path: Path, get_db_fn, plan_fn) -> dict:
    probes: list[dict] = []
    ran_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for src, dst in PROBE_CORRIDORS:
        t0 = time.perf_counter()
        try:
            req = JourneyPlanRequest(
                source_stop_id=src,
                destination_stop_id=dst,
                departure_time="10:00",  # Daytime probe window so checks work at night too
                max_interchanges=2,
            )
            res = plan_fn(req)
            elapsed_ms = round((time.perf_counter() - t0) * 1000)

            violations = []
            for opt in res.options:
                if opt.interchanges_count == 0 and opt.total_waiting_mins != 0:
                    violations.append(f"{opt.route_summary}: direct wait leak")
                if opt.total_duration_mins > 180:
                    violations.append(f"{opt.route_summary}: >3h travel")
                if opt.first_bus_eta_mins > 120:
                    violations.append(f"{opt.route_summary}: >2h ETA")

            passed = res.total_options > 0 and len(violations) == 0
            note = (
                f"{res.total_options} active, {len(res.later_buses)} later"
                if passed
                else "; ".join(violations) or "0 active routes at 10:00"
            )
            probes.append(
                {
                    "src": src,
                    "dst": dst,
                    "passed": passed,
                    "options_count": res.total_options,
                    "later_count": len(res.later_buses),
                    "latency_ms": elapsed_ms,
                    "note": note,
                }
            )
            if violations:
                record_anomaly(
                    "/api/ops/run-agent",
                    "PROBE_INVARIANT_FAIL",
                    "ERROR",
                    f"{src} -> {dst}: {note}",
                    "Flagged for review",
                )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000)
            probes.append(
                {
                    "src": src,
                    "dst": dst,
                    "passed": False,
                    "options_count": 0,
                    "later_count": 0,
                    "latency_ms": elapsed_ms,
                    "note": str(exc)[:120],
                }
            )

    conn = get_db_fn()
    try:
        drift_alerts = check_crowd_report_drift(conn)
    finally:
        conn.close()

    storage = inspect_storage_environment(gtfs_db_path)
    anomalies = get_recent_anomalies(limit=25)

    advisor = _try_gemini_advisor(probes, anomalies, drift_alerts, storage) or _run_deterministic_advisor(
        probes, anomalies, drift_alerts, storage
    )

    probes_passed = sum(1 for p in probes if p["passed"])
    summary = {
        "probes": probes,
        "drift_alerts": drift_alerts,
        "storage": storage,
        "advisor": advisor,
    }
    save_agent_run(
        advisor_mode=advisor["mode"],
        probes_passed=probes_passed,
        probes_total=len(probes),
        anomalies_seen=len(anomalies),
        summary=summary,
    )

    return {
        "ran_at": ran_at,
        "probes_passed": probes_passed,
        "probes_total": len(probes),
        "anomalies": anomalies,
        **summary,
    }