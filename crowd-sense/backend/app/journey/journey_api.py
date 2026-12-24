from datetime import datetime
from fastapi import APIRouter, HTTPException

from .insight_models import InsightRequest, InsightResponse
from .smart_insights import attach_insights_context, answer_insight
from .eta_calculator import parse_clock_to_seconds, seconds_to_clock
from .interchange_engine import MAX_TRAVEL_MINS, build_journey_option
from .journey_models import (
    JourneyOption,
    JourneyPlanRequest,
    JourneyPlanResponse,
    LaterBusInfo,
)
from .journey_ranker import rank_and_summarize_journeys
from .route_engine import discover_candidate_paths, resolve_stop_group

router = APIRouter(prefix="/api/journey", tags=["Smart Journey Planner"])


@router.post("/plan", response_model=JourneyPlanResponse)
def plan_journey(payload: JourneyPlanRequest):
    from app.main import ML_MODEL, get_db, predict_batch

    conn = get_db()
    try:
        src_primary, src_bays = resolve_stop_group(conn, payload.source_stop_id)
        dst_primary, dst_bays = resolve_stop_group(conn, payload.destination_stop_id)

        if not src_primary:
            raise HTTPException(status_code=404, detail=f"Source stop '{payload.source_stop_id}' not found")
        if not dst_primary:
            raise HTTPException(status_code=404, detail=f"Destination stop '{payload.destination_stop_id}' not found")
        if src_primary["stop_id"] == dst_primary["stop_id"]:
            raise HTTPException(status_code=400, detail="Source and destination stops cannot be the same")

        now_dt = datetime.now()
        day_of_week = payload.day_of_week if payload.day_of_week is not None else now_dt.weekday()
        is_now = payload.departure_time.strip().lower() == "now"

        base_secs = parse_clock_to_seconds(payload.departure_time)
        if base_secs is None:
            base_secs = now_dt.hour * 3600 + now_dt.minute * 60 + now_dt.second
        ref_secs = base_secs + (payload.delay_offset_mins * 60)

        raw_paths = discover_candidate_paths(
            conn=conn,
            src_bays=src_bays,
            dst_bays=dst_bays,
            max_interchanges=payload.max_interchanges,
            max_walking_distance_m=payload.preferences.max_walking_distance_m,
        )

        valid_options: list[JourneyOption] = []
        later_buses: list[LaterBusInfo] = []
        seen_later_keys: set[tuple[str, str]] = set()

        for idx, raw_legs in enumerate(raw_paths):
            built = build_journey_option(
                conn=conn,
                predict_fn=predict_batch,
                model_loaded=(ML_MODEL is not None),
                raw_legs=raw_legs,
                ref_seconds=ref_secs,
                day_of_week=day_of_week,
                is_now=is_now and payload.delay_offset_mins == 0,
                prefs=payload.preferences,
                journey_idx=idx,
                src_primary=src_primary,
                dst_primary=dst_primary,
            )
            if isinstance(built, JourneyOption):
                if built.total_duration_mins <= MAX_TRAVEL_MINS:
                    valid_options.append(built)
            elif isinstance(built, LaterBusInfo):
                dedup_key = (built.route_summary, built.next_arrival_clock)
                if dedup_key not in seen_later_keys:
                    seen_later_keys.add(dedup_key)
                    later_buses.append(built)

        later_buses.sort(key=lambda x: x.next_arrival_clock)

        ranked_options, summary_tiles = rank_and_summarize_journeys(
            options=valid_options,
            priority=payload.preferences.priority,
            show_high_crowd=payload.preferences.show_high_crowd,
        )

        crowd_counts = {
            "LOW": sum(1 for o in ranked_options if o.overall_crowd_level.value == "LOW"),
            "MODERATE": sum(1 for o in ranked_options if o.overall_crowd_level.value == "MODERATE"),
            "HIGH": sum(1 for o in ranked_options if o.overall_crowd_level.value == "HIGH"),
            "UNKNOWN": sum(1 for o in ranked_options if o.overall_crowd_level.value == "UNKNOWN"),
        }

        response = JourneyPlanResponse(
            source_stop_id=src_primary["stop_id"],
            source_stop_name=src_primary["stop_name"],
            destination_stop_id=dst_primary["stop_id"],
            destination_stop_name=dst_primary["stop_name"],
            departure_clock=seconds_to_clock(ref_secs),
            day_of_week=day_of_week,
            priority=payload.preferences.priority,
            total_options=len(ranked_options),
            crowd_counts=crowd_counts,
            comparison_summary=summary_tiles,
            options=ranked_options,
            later_buses=later_buses[:12],
        )
        attach_insights_context(response)
        return response
    finally:
        conn.close()


@router.post("/insights", response_model=InsightResponse)
def journey_insights(payload: InsightRequest):
    return answer_insight(payload)
