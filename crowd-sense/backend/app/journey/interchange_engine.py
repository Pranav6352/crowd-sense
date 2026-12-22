import math
import sqlite3
from typing import Callable, Optional, Union

from .crowd_evaluator import BUS_CAPACITY, classify_crowd_category, evaluate_leg_crowd
from .eta_calculator import compute_leg_timing, seconds_to_clock
from .journey_models import (
    BusLeg,
    CrowdCategory,
    DataFreshness,
    InterchangeDetail,
    JourneyOption,
    JourneyPreferences,
    LaterBusInfo,
    StopPoint,
)
from .transfer_validator import validate_transfer_connection

MAX_TRAVEL_MINS = 180  # Exclude any journey with > 3 hours total travelling time


def _combine_freshness(items: list[DataFreshness]) -> DataFreshness:
    if not items:
        return DataFreshness.UNKNOWN
    if all(x == DataFreshness.LIVE for x in items):
        return DataFreshness.LIVE
    if any(x == DataFreshness.LIVE for x in items):
        return DataFreshness.ESTIMATED
    if any(x == DataFreshness.SCHEDULED for x in items):
        return DataFreshness.SCHEDULED
    if any(x == DataFreshness.ESTIMATED for x in items):
        return DataFreshness.ESTIMATED
    return DataFreshness.UNKNOWN


def build_journey_option(
    conn: sqlite3.Connection,
    predict_fn: Callable[[list[dict], int, int], list[int]],
    model_loaded: bool,
    raw_legs: list[dict],
    ref_seconds: int,
    day_of_week: int,
    is_now: bool,
    prefs: JourneyPreferences,
    journey_idx: int,
    src_primary: Optional[dict] = None,
    dst_primary: Optional[dict] = None,
) -> Optional[Union[JourneyOption, LaterBusInfo]]:
    """
    Build a JourneyOption when the bus arrives within 2 hours (<= 120 mins) and
    total bus travelling time is <= 3 hours (<= 180 mins).
    Routes requiring > 3 hours of travelling time are rejected immediately.
    """
    built_legs: list[BusLeg] = []
    interchanges: list[InterchangeDetail] = []
    current_ref_secs = ref_seconds
    interchange_waiting_mins = 0
    total_walking_m = 0
    total_walking_mins = 0

    first_board_stop = raw_legs[0]["board_stop"]
    last_drop_stop = raw_legs[-1]["drop_stop"]

    initial_walk_m = int(first_board_stop.get("walk_from_primary_m") or 0)
    initial_walk_mins = max(1, math.ceil(initial_walk_m / 75.0)) if initial_walk_m >= 35 else 0
    if initial_walk_mins > 0:
        current_ref_secs += initial_walk_mins * 60
        total_walking_m += initial_walk_m
        total_walking_mins += initial_walk_mins
    else:
        initial_walk_m = 0

    final_walk_m = int(last_drop_stop.get("walk_to_primary_m") or 0)
    final_walk_mins = max(1, math.ceil(final_walk_m / 75.0)) if final_walk_m >= 35 else 0
    if final_walk_mins == 0:
        final_walk_m = 0

    for idx, rleg in enumerate(raw_legs):
        seg_stops = rleg["segment_stops"]
        board_stop = rleg["board_stop"]
        drop_stop = rleg["drop_stop"]
        route_id = rleg["route_id"]
        route_num = rleg["route_number"]

        # Find the estimated departure before scoring crowd; a passenger
        # searching at 08:55 could actually board during the 09:00 hour.
        timing_args = dict(
            conn=conn,
            route_id=route_id,
            board_stop_id=board_stop["stop_id"],
            segment_stops=seg_stops,
            ref_seconds=current_ref_secs,
            is_now=is_now and idx == 0 and initial_walk_mins == 0,
            fallback_offset_idx=journey_idx + idx,
        )
        timing = compute_leg_timing(**timing_args, crowd_level="UNKNOWN")

        def boarding_slot(timing_info: dict) -> tuple[int, int]:
            seconds = timing_info["departure_secs"]
            return (day_of_week + seconds // 86400) % 7, (seconds % 86400) // 3600

        def estimate_crowd(slot: tuple[int, int]) -> dict:
            return evaluate_leg_crowd(
                conn=conn,
                predict_fn=predict_fn,
                model_loaded=model_loaded,
                route_id=route_id,
                board_stop=board_stop,
                segment_stops=seg_stops,
                day_of_week=slot[0],
                boarding_hour=slot[1],
            )

        if timing["within_2_hours"]:
            slot = boarding_slot(timing)
            crowd_info = estimate_crowd(slot)
            # Preserve the existing crowd-related dwell estimate. If the
            # adjustment crosses an hour boundary, use the final boarding slot.
            if crowd_info["crowd_level"] in (CrowdCategory.MODERATE, CrowdCategory.HIGH):
                timing = compute_leg_timing(
                    **timing_args, crowd_level=crowd_info["crowd_level"].value
                )
                final_slot = boarding_slot(timing)
                if final_slot != slot and timing["within_2_hours"]:
                    crowd_info = estimate_crowd(final_slot)

        # If bus arrives beyond 2 hours, do NOT include in active journey options
        if not timing["within_2_hours"]:
            if idx == 0:
                est_other_legs_mins = sum(
                    max(4, round(max(1, len(lg["segment_stops"]) - 1) * 1.8))
                    for lg in raw_legs[1:]
                )
                if timing["travel_duration_mins"] + est_other_legs_mins > MAX_TRAVEL_MINS:
                    return None
                route_nums = [lg["route_number"] for lg in raw_legs]
                return LaterBusInfo(
                    route_id=str(route_id),
                    route_number=str(route_num),
                    route_name=rleg["route_name"],
                    route_summary=" → ".join(route_nums),
                    board_stop_name=board_stop["stop_name"],
                    drop_stop_name=last_drop_stop["stop_name"],
                    next_arrival_clock=timing["departure_clock"],
                    is_direct=(len(raw_legs) == 1),
                    interchanges_count=len(raw_legs) - 1,
                )
            return None

        if idx > 0:
            prev_leg = built_legs[-1]
            prev_arrival_secs = current_ref_secs
            conn_arrival_secs = timing["departure_secs"]

            xfer_check = validate_transfer_connection(
                alight_stop={
                    "stop_id": prev_leg.drop_stop_id,
                    "lat": prev_leg.drop_lat,
                    "lon": prev_leg.drop_lon,
                },
                board_stop={
                    "stop_id": board_stop["stop_id"],
                    "lat": board_stop.get("lat"),
                    "lon": board_stop.get("lon"),
                },
                first_bus_arrival_secs=prev_arrival_secs,
                connecting_bus_arrival_secs=conn_arrival_secs,
                max_walking_distance_m=prefs.max_walking_distance_m,
                min_safety_buffer_mins=prefs.min_safety_buffer_mins,
            )

            if not xfer_check["is_valid"]:
                return None

            interchange_waiting_mins += xfer_check["waiting_time_mins"]
            total_walking_m += xfer_check["walking_distance_m"]
            total_walking_mins += xfer_check["walking_time_mins"]

            interchanges.append(
                InterchangeDetail(
                    interchange_number=idx,
                    alight_stop_id=prev_leg.drop_stop_id,
                    alight_stop_name=prev_leg.drop_stop_name,
                    alight_lat=prev_leg.drop_lat,
                    alight_lon=prev_leg.drop_lon,
                    board_stop_id=board_stop["stop_id"],
                    board_stop_name=board_stop["stop_name"],
                    board_lat=board_stop.get("lat"),
                    board_lon=board_stop.get("lon"),
                    from_route_number=prev_leg.route_number,
                    to_route_number=route_num,
                    first_bus_arrival_clock=prev_leg.arrival_clock,
                    connecting_bus_arrival_clock=timing["departure_clock"],
                    walking_distance_m=xfer_check["walking_distance_m"],
                    walking_time_mins=xfer_check["walking_time_mins"],
                    waiting_time_mins=xfer_check["waiting_time_mins"],
                    transfer_buffer_mins=xfer_check["transfer_buffer_mins"],
                    safety_buffer_mins=prefs.min_safety_buffer_mins,
                    is_opposite_side=xfer_check["is_opposite_side"],
                    pedestrian_accessible=xfer_check["pedestrian_accessible"],
                    accessibility_note=xfer_check["accessibility_note"],
                    connecting_crowd_level=crowd_info["crowd_level"],
                    connecting_occupancy=crowd_info["predicted_occupancy"],
                )
            )

        stop_predictions = crowd_info["stop_predictions"]
        poly_points = []
        for stop_idx, st in enumerate(seg_stops):
            point = stop_predictions[stop_idx] if stop_predictions else {}
            poly_points.append(StopPoint(
                stop_id=str(st["stop_id"]),
                stop_name=st["stop_name"],
                lat=st.get("lat"),
                lon=st.get("lon"),
                crowd_level=point.get("crowd_level", CrowdCategory.UNKNOWN),
                predicted_passengers=point.get("predicted_passengers"),
                occupancy_pct=point.get("occupancy_pct"),
            ))

        leg_obj = BusLeg(
            leg_number=idx + 1,
            route_id=route_id,
            route_number=route_num,
            route_name=rleg["route_name"],
            board_stop_id=str(board_stop["stop_id"]),
            board_stop_name=board_stop["stop_name"],
            board_lat=board_stop.get("lat"),
            board_lon=board_stop.get("lon"),
            drop_stop_id=str(drop_stop["stop_id"]),
            drop_stop_name=drop_stop["stop_name"],
            drop_lat=drop_stop.get("lat"),
            drop_lon=drop_stop.get("lon"),
            stops_count=max(1, len(seg_stops) - 1),
            arrival_eta_mins=timing["arrival_eta_mins"],
            departure_clock=timing["departure_clock"],
            arrival_clock=timing["arrival_clock"],
            travel_duration_mins=timing["travel_duration_mins"],
            frequency_mins=timing["frequency_mins"],
            frequency_label=timing["frequency_label"],
            is_high_frequency=timing["is_high_frequency"],
            eta_source=timing["eta_source"],
            current_occupancy=crowd_info["current_occupancy"],
            predicted_occupancy=crowd_info["predicted_occupancy"],
            occupancy_pct=crowd_info["occupancy_pct"],
            peak_occupancy=crowd_info["peak_occupancy"],
            peak_occupancy_pct=crowd_info["peak_occupancy_pct"],
            crowd_level=crowd_info["crowd_level"],
            crowd_label_text=crowd_info["crowd_label_text"],
            crowd_source=crowd_info["crowd_source"],
            prediction_timestamp=crowd_info["prediction_timestamp"],
            confidence=crowd_info["confidence"],
            high_crowd_warning=crowd_info["high_crowd_warning"],
            live_vehicles_count=timing["live_vehicles_count"],
            polyline_stops=poly_points,
        )
        built_legs.append(leg_obj)
        current_ref_secs = timing["arrival_secs"]

    if final_walk_mins > 0:
        current_ref_secs += final_walk_mins * 60
        total_walking_m += final_walk_m
        total_walking_mins += final_walk_mins

    first_leg = built_legs[0]
    last_leg = built_legs[-1]

    bus_travel_only_mins = max(1, sum(lg.travel_duration_mins for lg in built_legs))

    # Do not consider or return journeys with total travelling time > 3 hours (180 mins)
    if bus_travel_only_mins > MAX_TRAVEL_MINS:
        return None

    # Rank the entire journey by its highest predicted crowd, not only
    # the first boarding stop of each leg.
    known_occs = [lg.peak_occupancy for lg in built_legs if lg.peak_occupancy is not None]
    peak_occ = max(known_occs) if known_occs else None
    peak_pct = round(peak_occ / BUS_CAPACITY * 100) if peak_occ is not None else None

    overall_crowd = classify_crowd_category(peak_occ)
    if overall_crowd == CrowdCategory.LOW and len(known_occs) < len(built_legs):
        overall_crowd = CrowdCategory.UNKNOWN

    has_high = overall_crowd == CrowdCategory.HIGH
    high_warn = next((lg.high_crowd_warning for lg in built_legs if lg.high_crowd_warning), None)

    confs = [lg.confidence for lg in built_legs if lg.confidence is not None]
    avg_conf = round(sum(confs) / len(confs), 2) if confs else None

    freshness = _combine_freshness([lg.eta_source for lg in built_legs] + [lg.crowd_source for lg in built_legs])

    route_nums = [lg.route_number for lg in built_legs]
    jid = f"jrn-{'-'.join(lg.route_id for lg in built_legs)}-{first_leg.board_stop_id}-{last_leg.drop_stop_id}"

    return JourneyOption(
        journey_id=jid,
        route_numbers=route_nums,
        route_summary=" → ".join(route_nums),
        is_direct=(len(built_legs) == 1),
        interchanges_count=len(built_legs) - 1,
        first_bus_eta_mins=first_leg.arrival_eta_mins,
        frequency_mins=first_leg.frequency_mins,
        frequency_label=first_leg.frequency_label,
        is_high_frequency=first_leg.is_high_frequency,
        departure_clock=seconds_to_clock(ref_seconds),
        destination_arrival_clock=seconds_to_clock(current_ref_secs),
        total_duration_mins=bus_travel_only_mins,
        total_waiting_mins=interchange_waiting_mins,
        total_walking_m=total_walking_m,
        total_walking_mins=total_walking_mins,
        initial_walk_m=initial_walk_m,
        final_walk_m=final_walk_m,
        source_lat=src_primary.get("lat") if src_primary else first_leg.board_lat,
        source_lon=src_primary.get("lon") if src_primary else first_leg.board_lon,
        dest_lat=dst_primary.get("lat") if dst_primary else last_leg.drop_lat,
        dest_lon=dst_primary.get("lon") if dst_primary else last_leg.drop_lon,
        peak_occupancy=peak_occ,
        peak_occupancy_pct=peak_pct,
        overall_crowd_level=overall_crowd,
        has_high_crowd=has_high,
        high_crowd_warning=high_warn,
        data_freshness=freshness,
        confidence=avg_conf,
        scores={},
        legs=built_legs,
        interchanges=interchanges,
        steps=[],
    )