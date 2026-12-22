from fastapi.testclient import TestClient

from app.main import app
from app.journey.journey_models import (
    BusLeg,
    ComparisonTile,
    CrowdCategory,
    DataFreshness,
    JourneyOption,
)
from app.journey.sanity_guard import enforce_journey_invariants, get_recent_anomalies


def _make_option(
    jid: str,
    route_num: str,
    ride_mins: int,
    reported_total: int,
    eta_mins: int,
    waiting_mins: int = 0,
    interchanges: int = 0,
    occupancy: int | None = 30,
    crowd: CrowdCategory = CrowdCategory.MODERATE,
) -> JourneyOption:
    leg = BusLeg(
        leg_number=1,
        route_id=f"R_{route_num}",
        route_number=route_num,
        route_name=f"Route {route_num}",
        board_stop_id="S1",
        board_stop_name="Secunderabad",
        drop_stop_id="S2",
        drop_stop_name="Mehdipatnam",
        stops_count=8,
        arrival_eta_mins=eta_mins,
        departure_clock="10:15",
        arrival_clock="10:55",
        travel_duration_mins=ride_mins,
        eta_source=DataFreshness.ESTIMATED,
        current_occupancy=occupancy,
        predicted_occupancy=occupancy,
        occupancy_pct=round((occupancy / 60) * 100) if occupancy is not None else None,
        crowd_level=crowd,
        crowd_label_text=f"{crowd.value} ({occupancy}/60)" if occupancy is not None else "LOW",
        crowd_source=DataFreshness.ESTIMATED,
        prediction_timestamp="2026-12-17 10:00:00",
    )
    return JourneyOption(
        journey_id=jid,
        route_numbers=[route_num],
        route_summary=route_num,
        is_direct=(interchanges == 0),
        interchanges_count=interchanges,
        first_bus_eta_mins=eta_mins,
        departure_clock="10:00",
        destination_arrival_clock="10:55",
        total_duration_mins=reported_total,
        total_waiting_mins=waiting_mins,
        total_walking_m=0,
        peak_occupancy=occupancy,
        peak_occupancy_pct=round((occupancy / 60) * 100) if occupancy is not None else None,
        overall_crowd_level=crowd,
        has_high_crowd=(crowd == CrowdCategory.HIGH),
        data_freshness=DataFreshness.ESTIMATED,
        scores={"balanced": 80.0},
        legs=[leg],
    )


def test_sanity_guard_fixes_and_quarantines(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_SENSE_RUNTIME_DIR", str(tmp_path))

    direct_wait_and_math = _make_option(
        "j1", "10H", ride_mins=40, reported_total=55, eta_mins=15, waiting_mins=15, interchanges=0
    )
    missing_crowd = _make_option(
        "j2", "5K", ride_mins=35, reported_total=35, eta_mins=10, occupancy=None, crowd=CrowdCategory.LOW
    )
    over_2h = _make_option("j3", "9F", ride_mins=30, reported_total=30, eta_mins=145)
    over_3h = _make_option("j4", "220", ride_mins=195, reported_total=195, eta_mins=12)

    tiles = [
        ComparisonTile(mode="fastest", title="Fastest", journey_id="j3", crowd_text="Moderate crowd"),
        ComparisonTile(mode="comfort", title="Comfort", journey_id="j2", crowd_text="Low crowd"),
        ComparisonTile(mode="balanced", title="Balanced", journey_id="j1", crowd_text="Moderate crowd"),
    ]

    clean_opts, later, repaired_tiles, _counts, fixes = enforce_journey_invariants(
        options=[direct_wait_and_math, missing_crowd, over_2h, over_3h],
        later_buses=[],
        summary_tiles=tiles,
    )

    assert fixes >= 4
    assert [o.journey_id for o in clean_opts] == ["j1", "j2"]
    assert clean_opts[0].total_waiting_mins == 0
    assert clean_opts[0].total_duration_mins == 40
    assert clean_opts[1].legs[0].crowd_level == CrowdCategory.UNKNOWN
    assert clean_opts[1].legs[0].crowd_label_text == "CROWD DATA UNAVAILABLE"
    assert len(later) == 1 and later[0].route_summary == "9F"
    assert all(t.journey_id in {"j1", "j2"} for t in repaired_tiles)

    logged_codes = {a["rule_code"] for a in get_recent_anomalies(limit=20)}
    assert {
        "DIRECT_ROUTE_WAIT_LEAK",
        "TRAVEL_MATH_MISMATCH",
        "MISSING_CROWD_ASSUMED",
        "OVER_2H_ETA_QUARANTINED",
        "OVER_3H_TRAVEL_DROPPED",
    }.issubset(logged_codes)


def test_ops_status_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_SENSE_RUNTIME_DIR", str(tmp_path))
    client = TestClient(app)
    resp = client.get("/api/ops/status")
    assert resp.status_code == 200
    body = resp.json()
    assert "storage" in body and "anomalies" in body and "last_run" in body