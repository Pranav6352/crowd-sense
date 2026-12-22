import sqlite3
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.journey.transfer_validator import validate_transfer_connection
from app.journey.journey_ranker import rank_and_summarize_journeys
from app.journey.journey_models import (
    BusLeg,
    CrowdCategory,
    DataFreshness,
    JourneyOption,
)


def _seed_test_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE stops (
            stop_id TEXT PRIMARY KEY,
            stop_name TEXT,
            stop_lat REAL,
            stop_lon REAL,
            route_count INTEGER,
            hub_score REAL
        );
        CREATE TABLE routes (
            route_id TEXT PRIMARY KEY,
            route_short_name TEXT,
            route_long_name TEXT
        );
        CREATE TABLE trips (
            trip_id TEXT PRIMARY KEY,
            route_id TEXT
        );
        CREATE TABLE stop_times (
            trip_id TEXT,
            stop_id TEXT,
            stop_sequence INTEGER,
            arrival_time TEXT
        );

        -- Stops: Rathifile -> RTC X Road -> Koti -> Afzalgunj
        INSERT INTO stops VALUES ('RATHIFILE', 'Rathifile Bus Stop', 17.4348, 78.5015, 95, 0.9);
        INSERT INTO stops VALUES ('RTC_X', 'RTC X Road', 17.4065, 78.4970, 60, 0.7);
        INSERT INTO stops VALUES ('KOTI', 'Koti Bus Terminal', 17.3850, 78.4867, 85, 0.85);
        INSERT INTO stops VALUES ('KOTI_OPP', 'Koti Women College Bay', 17.3858, 78.4872, 40, 0.6);
        INSERT INTO stops VALUES ('FAR_STOP', 'Far Suburb Bay', 17.3920, 78.4950, 10, 0.2);
        INSERT INTO stops VALUES ('AFZALGUNJ', 'Afzalgunj Bus Stop', 17.3753, 78.4804, 90, 0.9);
        INSERT INTO stops VALUES ('ISOLATED', 'Unconnected Outpost', 17.5500, 78.6500, 1, 0.1);

        -- Direct Route 1J (Fastest)
        INSERT INTO routes VALUES ('R_1J', '1J', 'Rathifile - Afzalgunj Express');
        INSERT INTO trips VALUES ('T_1J', 'R_1J');
        INSERT INTO stop_times VALUES ('T_1J', 'RATHIFILE', 1, '09:05:00');
        INSERT INTO stop_times VALUES ('T_1J', 'RTC_X', 2, '09:14:00');
        INSERT INTO stop_times VALUES ('T_1J', 'AFZALGUNJ', 3, '09:24:00');

        -- Direct Route 86 (Slower)
        INSERT INTO routes VALUES ('R_86', '86', 'Secunderabad - Afzalgunj Ordinary');
        INSERT INTO trips VALUES ('T_86', 'R_86');
        INSERT INTO stop_times VALUES ('T_86', 'RATHIFILE', 1, '09:10:00');
        INSERT INTO stop_times VALUES ('T_86', 'RTC_X', 2, '09:25:00');
        INSERT INTO stop_times VALUES ('T_86', 'KOTI', 3, '09:36:00');
        INSERT INTO stop_times VALUES ('T_86', 'AFZALGUNJ', 4, '09:46:00');

        -- 1-Interchange: Route 10H (Rathifile -> Koti) + Route 2U (Koti_OPP -> Afzalgunj)
        INSERT INTO routes VALUES ('R_10H', '10H', 'Secunderabad - Koti');
        INSERT INTO trips VALUES ('T_10H', 'R_10H');
        INSERT INTO stop_times VALUES ('T_10H', 'RATHIFILE', 1, '09:04:00');
        INSERT INTO stop_times VALUES ('T_10H', 'KOTI', 2, '09:20:00');

        INSERT INTO routes VALUES ('R_2U', '2U', 'Koti - Afzalgunj');
        INSERT INTO trips VALUES ('T_2U', 'R_2U');
        INSERT INTO stop_times VALUES ('T_2U', 'KOTI_OPP', 1, '09:28:00');
        INSERT INTO stop_times VALUES ('T_2U', 'AFZALGUNJ', 2, '09:36:00');

        -- 2-Interchange bridge: Rathifile -> RTC_X (R_5K) -> Koti (R_113) -> Afzalgunj (R_2U)
        INSERT INTO routes VALUES ('R_5K', '5K', 'Secunderabad - RTC X');
        INSERT INTO trips VALUES ('T_5K', 'R_5K');
        INSERT INTO stop_times VALUES ('T_5K', 'RATHIFILE', 1, '09:02:00');
        INSERT INTO stop_times VALUES ('T_5K', 'RTC_X', 2, '09:10:00');

        INSERT INTO routes VALUES ('R_113', '113', 'RTC X - Koti');
        INSERT INTO trips VALUES ('T_113', 'R_113');
        INSERT INTO stop_times VALUES ('T_113', 'RTC_X', 1, '09:16:00');
        INSERT INTO stop_times VALUES ('T_113', 'KOTI_OPP', 2, '09:23:00');
        """
    )
    conn.commit()
    conn.close()


def test_journey_planner_end_to_end(tmp_path, monkeypatch):
    import app.main as main_mod

    test_db = tmp_path / "test_gtfs.db"
    _seed_test_db(test_db)
    monkeypatch.setattr(main_mod, "DB_PATH", test_db)

    client = TestClient(app)

    # 1. Plan journey from Rathifile to Afzalgunj at 09:00
    resp = client.post(
        "/api/journey/plan",
        json={
            "source_stop_id": "RATHIFILE",
            "destination_stop_id": "AFZALGUNJ",
            "departure_time": "09:00",
            "day_of_week": 2,
            "max_interchanges": 2,
            "preferences": {
                "priority": "balanced",
                "max_walking_distance_m": 400,
                "show_high_crowd": True,
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_options"] >= 2
    assert len(data["comparison_summary"]) == 3

    # Verify direct routes 1J and 86 are both discovered without duplicates
    summaries = [o["route_summary"] for o in data["options"]]
    assert "1J" in summaries
    assert "86" in summaries
    assert len(summaries) == len(set(summaries))

    # 2. Verify unconnected stop returns 0 available journeys cleanly
    empty_resp = client.post(
        "/api/journey/plan",
        json={
            "source_stop_id": "ISOLATED",
            "destination_stop_id": "RATHIFILE",
            "departure_time": "09:00",
            "max_interchanges": 2,
        },
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total_options"] == 0


def test_transfer_validator_rejects_early_and_far_connections():
    # Connecting bus arrives BEFORE first bus finishes walking -> must reject
    tight = validate_transfer_connection(
        alight_stop={"stop_id": "KOTI", "lat": 17.3850, "lon": 78.4867},
        board_stop={"stop_id": "KOTI_OPP", "lat": 17.3858, "lon": 78.4872},
        first_bus_arrival_secs=9 * 3600 + 20 * 60,
        connecting_bus_arrival_secs=9 * 3600 + 21 * 60,
        max_walking_distance_m=400,
        min_safety_buffer_mins=2,
    )
    assert tight["is_valid"] is False

    # Walking distance > 400m -> must reject
    far = validate_transfer_connection(
        alight_stop={"stop_id": "KOTI", "lat": 17.3850, "lon": 78.4867},
        board_stop={"stop_id": "FAR_STOP", "lat": 17.3920, "lon": 78.4950},
        first_bus_arrival_secs=9 * 3600 + 20 * 60,
        connecting_bus_arrival_secs=9 * 3600 + 45 * 60,
        max_walking_distance_m=400,
    )
    assert far["is_valid"] is False


def test_ranker_preserves_high_crowd_fast_option():
    def _make_opt(jid: str, rnum: str, dur: int, pax: int, crowd: CrowdCategory) -> JourneyOption:
        leg = BusLeg(
            leg_number=1,
            route_id=rnum,
            route_number=rnum,
            route_name=f"Route {rnum}",
            board_stop_id="S1",
            board_stop_name="Rathifile",
            drop_stop_id="S2",
            drop_stop_name="Afzalgunj",
            stops_count=5,
            arrival_eta_mins=3,
            departure_clock="09:03",
            arrival_clock="09:23",
            travel_duration_mins=dur - 3,
            eta_source=DataFreshness.SCHEDULED,
            current_occupancy=pax,
            predicted_occupancy=pax,
            occupancy_pct=round((pax / 60) * 100),
            crowd_level=crowd,
            crowd_label_text=f"{crowd.value} ({pax}/60)",
            crowd_source=DataFreshness.ESTIMATED,
            prediction_timestamp="2026-12-16 09:00:00",
        )
        return JourneyOption(
            journey_id=jid,
            route_numbers=[rnum],
            route_summary=rnum,
            is_direct=True,
            interchanges_count=0,
            first_bus_eta_mins=3,
            departure_clock="09:00",
            destination_arrival_clock="09:23",
            total_duration_mins=dur,
            total_waiting_mins=3,
            total_walking_m=0,
            peak_occupancy=pax,
            peak_occupancy_pct=round((pax / 60) * 100),
            overall_crowd_level=crowd,
            has_high_crowd=(crowd == CrowdCategory.HIGH),
            data_freshness=DataFreshness.ESTIMATED,
            scores={},
            legs=[leg],
        )

    fast_high = _make_opt("j-fast", "1J", 20, 55, CrowdCategory.HIGH)
    slow_low = _make_opt("j-low", "86", 35, 18, CrowdCategory.LOW)
    bal_mod = _make_opt("j-bal", "2", 28, 35, CrowdCategory.MODERATE)

    ranked, tiles = rank_and_summarize_journeys(
        [fast_high, slow_low, bal_mod], priority="fastest", show_high_crowd=True
    )

    # HIGH crowd fast bus MUST remain present and rank #1 in 'fastest' mode
    assert len(ranked) == 3
    assert ranked[0].journey_id == "j-fast"
    assert ranked[0].overall_crowd_level == CrowdCategory.HIGH
    assert tiles[0].duration_mins == 20
    assert tiles[1].duration_mins == 35
    assert tiles[2].duration_mins == 28