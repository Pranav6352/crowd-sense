from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

Provenance = Literal["estimated", "reported", "verified", "unavailable"]

CROWD_TIERS = (
    "Low",
    "Moderate",
    "High",
    "Very High",
    "Overcrowded",
    "Critical",
)

FEEDBACK_CATEGORIES = (
    "empty_bus",
    "seats_available",
    "mostly_standing",
    "very_crowded",
    "footboard_passengers",
    "unable_to_board",
)


@dataclass(frozen=True)
class BusCapacityConfig:
    category: str
    seating_capacity: int
    intended_standing_capacity: int
    intended_total_capacity: int
    capacity_source: str
    is_verified: bool = False


@dataclass(frozen=True)
class CrowdThresholds:
    # Prototype thresholds only — not official TGSRTC safety limits.
    moderate_pct: float = 60.0
    high_pct: float = 85.0
    very_high_pct: float = 100.0
    overcrowded_pct: float = 120.0
    critical_pct: float = 140.0
    is_prototype: bool = True


DEFAULT_CAPACITIES: dict[str, BusCapacityConfig] = {
    "ordinary": BusCapacityConfig("ordinary", 42, 18, 60, "prototype_assumption", False),
    "metro_express": BusCapacityConfig("metro_express", 45, 15, 60, "prototype_assumption", False),
    "ac_pushpak": BusCapacityConfig("ac_pushpak", 40, 8, 48, "prototype_assumption", False),
}


@dataclass
class FeedbackReport:
    report_id: str
    route_id: str
    stop_id: str | None
    category: str
    created_at: datetime
    trip_id: str | None = None
    reporter_id: str | None = None
    reporter_reliability: float = 0.5
    ttl_seconds: int = 900

    def is_expired(self, now: datetime | None = None) -> bool:
        ref = now or datetime.now(timezone.utc)
        return (ref - self.created_at).total_seconds() > self.ttl_seconds


def compute_occupancy_metrics(
    total_passenger_count: float,
    capacity: BusCapacityConfig,
    *,
    seated_count: float | None = None,
    standing_count: float | None = None,
    footboard_count: float | None = None,
    has_verified_subcounts: bool = False,
) -> dict:
    pax = max(0.0, float(total_passenger_count))  # Never cap at intended capacity.
    denom = max(1, int(capacity.intended_total_capacity))
    occ_pct = round((pax / denom) * 100.0, 1)
    return {
        "seated_count": seated_count if has_verified_subcounts else None,
        "standing_count": standing_count if has_verified_subcounts else None,
        "footboard_count": footboard_count if has_verified_subcounts else None,
        "seated_status": "verified" if has_verified_subcounts and seated_count is not None else "unavailable",
        "standing_status": "verified" if has_verified_subcounts and standing_count is not None else "unavailable",
        "footboard_status": "verified" if has_verified_subcounts and footboard_count is not None else "unavailable",
        "total_passenger_count": pax,
        "seating_capacity": capacity.seating_capacity,
        "standing_capacity": capacity.intended_standing_capacity,
        "intended_total_capacity": capacity.intended_total_capacity,
        "occupancy_percentage": occ_pct,
        "capacity_category": capacity.category,
        "capacity_source": capacity.capacity_source,
        "capacity_verified": capacity.is_verified,
    }


def classify_crowd(
    occupancy_percentage: float,
    *,
    footboard_reported: bool = False,
    unable_to_board_reported: bool = False,
    thresholds: CrowdThresholds = CrowdThresholds(),
) -> dict:
    if footboard_reported and occupancy_percentage >= thresholds.overcrowded_pct:
        tier = "Critical"
    elif footboard_reported or unable_to_board_reported:
        tier = "Overcrowded" if occupancy_percentage < thresholds.critical_pct else "Critical"
    elif occupancy_percentage >= thresholds.critical_pct:
        tier = "Critical"
    elif occupancy_percentage >= thresholds.overcrowded_pct:
        tier = "Overcrowded"
    elif occupancy_percentage >= thresholds.very_high_pct:
        tier = "Very High"
    elif occupancy_percentage >= thresholds.high_pct:
        tier = "High"
    elif occupancy_percentage >= thresholds.moderate_pct:
        tier = "Moderate"
    else:
        tier = "Low"
    return {
        "crowd_level": tier,
        "unsafe_footboard_flag": bool(footboard_reported or tier in ("Overcrowded", "Critical")),
        "thresholds_are_prototype": thresholds.is_prototype,
    }


def propagate_sequential_occupancy(
    stops: list[dict],
    initial_occupancy: float,
    boardings: list[float] | None = None,
    alightings: list[float] | None = None,
) -> list[dict]:
    occ = max(0.0, float(initial_occupancy))
    result: list[dict] = []
    for idx, stop in enumerate(stops):
        if boardings is not None and alightings is not None and idx < len(boardings) and idx < len(alightings):
            b = max(0.0, float(boardings[idx]))
            a = 0.0 if idx == 0 else min(occ, max(0.0, float(alightings[idx])))
            occ = max(0.0, occ + b - a)
            mode = "boarding_alighting_balance"
        else:
            occ = max(0.0, float(stop.get("baseline_occupancy", occ)))
            mode = "baseline_fallback_no_labels"
        result.append({**stop, "predicted_passengers": round(occ, 1), "propagation_mode": mode})
    return result


def deduplicate_reports(reports: list[FeedbackReport], window_seconds: int = 120) -> list[FeedbackReport]:
    ordered = sorted(reports, key=lambda r: r.created_at)
    seen: dict[tuple, datetime] = {}
    kept: list[FeedbackReport] = []
    for rep in ordered:
        key = (rep.reporter_id or "anon", rep.route_id, rep.stop_id or "", rep.category)
        prev = seen.get(key)
        if prev is not None and (rep.created_at - prev).total_seconds() < window_seconds:
            continue
        seen[key] = rep.created_at
        kept.append(rep)
    return kept


def estimate_layered_occupancy(
    baseline_pax: float,
    capacity: BusCapacityConfig,
    reports: list[FeedbackReport],
    *,
    now: datetime | None = None,
    model_age_mins: float = 0.0,
    has_gps_telemetry: bool = False,
) -> dict:
    ref = now or datetime.now(timezone.utc)
    active = deduplicate_reports([r for r in reports if not r.is_expired(ref)])

    category_ratios = {
        "empty_bus": 0.15,
        "seats_available": 0.55,
        "mostly_standing": 0.95,
        "very_crowded": 1.15,
        "footboard_passengers": 1.35,
        "unable_to_board": 1.45,
    }

    weighted_sum = 0.0
    weight_total = 0.0
    ratios: list[float] = []
    footboard_seen = False
    unable_seen = False

    for rep in active:
        age_mins = max(0.0, (ref - rep.created_at).total_seconds() / 60.0)
        freshness = max(0.1, 1.0 - (age_mins / max(1.0, rep.ttl_seconds / 60.0)))
        w = max(0.05, min(0.35, rep.reporter_reliability * freshness))  # Single report cannot fully override ML.
        ratio = category_ratios.get(rep.category, 0.85)
        ratios.append(ratio)
        weighted_sum += (ratio * capacity.intended_total_capacity) * w
        weight_total += w
        if rep.category == "footboard_passengers":
            footboard_seen = True
        if rep.category == "unable_to_board":
            unable_seen = True

    layer_a = max(0.0, float(baseline_pax))
    if weight_total > 0:
        blend = min(0.45, weight_total)
        reported_target = weighted_sum / weight_total
        estimated_pax = (1.0 - blend) * layer_a + blend * reported_target
        provenance: Provenance = "reported"
    else:
        estimated_pax = layer_a
        provenance = "estimated"

    agreement = 1.0
    if len(ratios) >= 2:
        spread = max(ratios) - min(ratios)
        agreement = max(0.0, 1.0 - min(1.0, spread))

    freshness_factor = 1.0 if not active else sum(
        max(0.0, 1.0 - ((ref - r.created_at).total_seconds() / r.ttl_seconds)) for r in active
    ) / len(active)
    age_penalty = min(0.35, max(0.0, model_age_mins / 180.0))
    gps_bonus = 0.1 if has_gps_telemetry else 0.0
    count_bonus = min(0.2, 0.05 * len(active))
    confidence_score = round(max(0.05, min(0.95, 0.45 + count_bonus + gps_bonus + 0.15 * agreement * freshness_factor - age_penalty)), 2)

    occ = compute_occupancy_metrics(estimated_pax, capacity)
    tier = classify_crowd(
        occ["occupancy_percentage"],
        footboard_reported=footboard_seen,
        unable_to_board_reported=unable_seen,
    )
    return {
        **occ,
        **tier,
        "provenance": provenance,
        "active_reports_count": len(active),
        "confidence_score": confidence_score,
        "confidence_band": "high" if confidence_score >= 0.75 else "medium" if confidence_score >= 0.45 else "low",
        "data_disclaimer": "Software-based estimate; not verified TGSRTC ETM/APC occupancy.",
    }