"""Regression tests for trip-position and segment-specific crowd estimates."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main
from app.journey.crowd_evaluator import evaluate_leg_crowd
from app.journey.journey_models import CrowdCategory, DataFreshness, JourneyPreferences, JourneyOption
from app.journey.interchange_engine import build_journey_option
from app.journey.route_engine import discover_candidate_paths, resolve_stop_group


def seed_routes(conn):
    conn.executescript("""
        CREATE TABLE stops (
            stop_id TEXT PRIMARY KEY, stop_name TEXT, stop_lat REAL,
            stop_lon REAL, route_count INTEGER, hub_score REAL
        );
        CREATE TABLE routes (
            route_id TEXT PRIMARY KEY, route_short_name TEXT, route_long_name TEXT
        );
        CREATE TABLE trips (trip_id TEXT PRIMARY KEY, route_id TEXT);
        CREATE TABLE stop_times (
            trip_id TEXT, stop_id TEXT, stop_sequence INTEGER, arrival_time TEXT
        );
        CREATE TABLE crowd_feedback (
            route_id TEXT, stop_id TEXT, day_of_week INTEGER,
            hour INTEGER, reported_passengers INTEGER
        );
        INSERT INTO stops VALUES
            ('START', 'Start', 17.40, 78.40, 2, 0.1),
            ('BEFORE', 'Before', 17.41, 78.41, 2, 0.1),
            ('BOARD', 'Board', 17.42, 78.42, 10, 0.2),
            ('HUB', 'Hub', 17.43, 78.43, 40, 0.9),
            ('DROP', 'Drop', 17.44, 78.44, 8, 0.3),
            ('END', 'End', 17.45, 78.45, 2, 0.1);
        INSERT INTO routes VALUES ('RA', 'A', 'Route A'), ('RB', 'B', 'Route B');
        INSERT INTO trips VALUES ('TA', 'RA'), ('TB', 'RB');
        INSERT INTO stop_times VALUES
            ('TA', 'START', 10, '08:50:00'),
            ('TA', 'BOARD', 20, '09:05:00'),
            ('TA', 'HUB', 30, '09:12:00'),
            ('TA', 'DROP', 40, '09:20:00'),
            ('TA', 'END', 50, '09:30:00'),
            ('TB', 'START', 1, '08:45:00'),
            ('TB', 'BEFORE', 2, '08:55:00'),
            ('TB', 'BOARD', 3, '09:10:00'),
            ('TB', 'DROP', 4, '09:25:00'),
            ('TB', 'END', 5, '09:35:00');
    """)
    conn.commit()


def predictor(items, day, hour):
    # Deterministic test double: distinct inputs, not arbitrary route IDs,
    # should produce different predictions.
    return [
        10 + round(30 * item["stop_progress"]) + round(30 * item["hub_score"])
        for item in items
    ]


class RouteCrowdTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.db = Path(self.tempdir.name) / "transit.db"
        self.conn = sqlite3.connect(self.db)
        self.conn.row_factory = sqlite3.Row
        self.addCleanup(self.conn.close)
        seed_routes(self.conn)

    def candidates(self):
        _, sources = resolve_stop_group(self.conn, "BOARD")
        _, destinations = resolve_stop_group(self.conn, "DROP")
        paths = discover_candidate_paths(self.conn, sources, destinations, max_interchanges=0)
        return {legs[0]["route_id"]: legs[0] for legs in paths}

    def evaluate(self, leg, predict_fn=predictor):
        return evaluate_leg_crowd(
            self.conn, predict_fn, True, leg["route_id"], leg["board_stop"],
            leg["segment_stops"], 1, 9,
        )

    def test_progress_uses_full_trip_and_not_selected_segment(self):
        legs = self.candidates()
        self.assertEqual([s["stop_progress"] for s in legs["RA"]["segment_stops"]],
                         [0.25, 0.5, 0.75])
        self.assertEqual([s["stop_progress"] for s in legs["RB"]["segment_stops"]],
                         [0.5, 0.75])

    def test_forward_scheduled_trip_is_preferred_to_reverse_candidate(self):
        self.conn.executescript("""
            INSERT INTO trips VALUES ('TA_REVERSE', 'RA');
            INSERT INTO stop_times VALUES
                ('TA_REVERSE', 'DROP', 1, '09:00:00'),
                ('TA_REVERSE', 'BOARD', 2, '09:10:00'),
                ('TA_REVERSE', 'START', 3, '09:20:00');
        """)
        leg = self.candidates()["RA"]
        self.assertEqual([s["trip_id"] for s in leg["segment_stops"]], ["TA"] * 3)
        self.assertEqual(leg["board_stop"]["stop_progress"], 0.25)

    def test_same_boarding_stop_can_have_different_route_predictions(self):
        legs = self.candidates()
        a, b = self.evaluate(legs["RA"]), self.evaluate(legs["RB"])
        self.assertEqual(a["predicted_occupancy"], 24)
        self.assertEqual(b["predicted_occupancy"], 31)
        self.assertEqual(a["peak_occupancy"], 52)
        self.assertEqual(b["peak_occupancy"], 41)
        self.assertEqual(a["peak_occupancy_pct"], 87)
        self.assertEqual(a["stop_predictions"][1]["predicted_passengers"], 52)
        self.assertIsNone(a["current_occupancy"])
        self.assertIsNone(a["confidence"])
        self.assertEqual(a["crowd_source"], DataFreshness.ESTIMATED)

    def test_identical_inputs_do_not_create_artificial_variation(self):
        leg = self.candidates()["RA"]
        a = self.evaluate(leg)
        b = self.evaluate({**leg, "route_id": "ANOTHER_ROUTE"})
        self.assertEqual(a["stop_predictions"], b["stop_predictions"])

    def test_feedback_affects_only_the_matching_route_and_stop(self):
        self.conn.executemany("INSERT INTO crowd_feedback VALUES (?, ?, ?, ?, ?)", [
            ("RA", "BOARD", 1, 9, 60),
            ("RB", "BOARD", 1, 9, 5),
            ("RA", "END", 1, 9, 60),
            ("RA", "HUB", 2, 9, 5),
        ])
        leg = self.candidates()["RA"]
        result = self.evaluate(leg)
        self.assertEqual(result["predicted_occupancy"], 40)
        self.assertEqual(result["stop_predictions"][1]["predicted_passengers"], 52)
        self.assertEqual(result["crowd_source"], DataFreshness.ESTIMATED)

    def test_missing_or_invalid_prediction_returns_unknown(self):
        leg = self.candidates()["RA"]
        with self.assertLogs("app.journey.crowd_evaluator", level="ERROR"):
            result = self.evaluate(leg, lambda *_: [20])
        self.assertIsNone(result["peak_occupancy"])
        self.assertEqual(result["crowd_level"], CrowdCategory.UNKNOWN)
        self.assertEqual(result["stop_predictions"], [])

    def test_transfer_journey_preserves_each_leg_and_the_overall_peak(self):
        self.conn.executescript("""
            INSERT INTO routes VALUES ('RC', 'C', 'Route C');
            INSERT INTO trips VALUES ('TC', 'RC');
            INSERT INTO stop_times VALUES
                ('TC', 'HUB', 1, '09:30:00'),
                ('TC', 'DROP', 2, '09:40:00');
        """)
        first = self.candidates()["RA"]
        first_points = first["segment_stops"][:2]
        first = {**first, "segment_stops": first_points, "drop_stop": first_points[-1]}
        _, source = resolve_stop_group(self.conn, "HUB")
        _, dest = resolve_stop_group(self.conn, "DROP")
        paths = discover_candidate_paths(self.conn, source, dest, max_interchanges=0)
        second = next(legs[0] for legs in paths if legs[0]["route_id"] == "RC")
        result = build_journey_option(
            self.conn, predictor, True, [first, second], 8 * 3600 + 55 * 60,
            1, False, JourneyPreferences(), 0,
        )
        self.assertIsInstance(result, JourneyOption)
        self.assertEqual(result.interchanges_count, 1)
        self.assertEqual([leg.predicted_occupancy for leg in result.legs], [24, 37])
        self.assertEqual([leg.peak_occupancy for leg in result.legs], [52, 49])
        self.assertEqual(result.peak_occupancy, 52)
        self.assertEqual(result.overall_crowd_level, CrowdCategory.HIGH)
        self.assertEqual(result.interchanges[0].connecting_occupancy, 37)

    def test_planner_reports_the_actual_peak_and_per_stop_estimates(self):
        slots = []

        def record_prediction(items, day, hour):
            slots.append((day, hour))
            return predictor(items, day, hour)

        with patch.object(main, "DB_PATH", self.db), patch.object(
            main, "predict_batch", side_effect=record_prediction
        ):
            response = TestClient(main.app).post("/api/journey/plan", json={
                "source_stop_id": "BOARD", "destination_stop_id": "DROP",
                "departure_time": "08:55", "day_of_week": 1,
                "max_interchanges": 0,
                "preferences": {"priority": "least_crowded", "show_high_crowd": True},
            })
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        options = {o["route_summary"]: o for o in data["options"]}
        self.assertEqual(set(options), {"A", "B"})
        self.assertEqual(options["A"]["peak_occupancy"], 52)
        self.assertEqual(options["A"]["overall_crowd_level"], "HIGH")
        self.assertEqual(options["A"]["legs"][0]["predicted_occupancy"], 24)
        self.assertEqual(options["A"]["legs"][0]["peak_occupancy"], 52)
        self.assertEqual([p["predicted_passengers"] for p in
                          options["A"]["legs"][0]["polyline_stops"]], [24, 52, 41])
        self.assertEqual(options["B"]["peak_occupancy"], 41)
        comfort = next(t for t in data["comparison_summary"] if t["mode"] == "comfort")
        self.assertEqual(comfort["route_summary"], "B")
        # Search at 08:55; both buses are scheduled in the 09:00 hour.
        self.assertTrue(slots)
        self.assertTrue(all(slot == (1, 9) for slot in slots))


if __name__ == "__main__":
    unittest.main()
