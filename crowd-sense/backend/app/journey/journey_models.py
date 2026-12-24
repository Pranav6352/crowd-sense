from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field
from .insight_models import InsightQuestion


class DataFreshness(str, Enum):
    LIVE = "LIVE"
    ESTIMATED = "ESTIMATED"
    SCHEDULED = "SCHEDULED"
    UNKNOWN = "UNKNOWN"


class CrowdCategory(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


class JourneyPreferences(BaseModel):
    priority: Literal["fastest", "least_crowded", "balanced"] = "balanced"
    max_walking_distance_m: int = Field(default=400, ge=50, le=1500)
    show_high_crowd: bool = True
    min_safety_buffer_mins: int = Field(default=2, ge=0, le=15)


class JourneyPlanRequest(BaseModel):
    source_stop_id: str = Field(..., min_length=1)
    destination_stop_id: str = Field(..., min_length=1)
    departure_time: str = Field(default="now")  # "now" or "HH:MM"
    day_of_week: Optional[int] = Field(default=None, ge=0, le=6)
    max_interchanges: int = Field(default=2, ge=0, le=2)
    preferences: JourneyPreferences = Field(default_factory=JourneyPreferences)
    delay_offset_mins: int = Field(default=0, ge=0, le=120)


class StopPoint(BaseModel):
    stop_id: str
    stop_name: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    crowd_level: CrowdCategory = CrowdCategory.UNKNOWN
    predicted_passengers: Optional[int] = None
    occupancy_pct: Optional[int] = None


class BusLeg(BaseModel):
    leg_number: int
    route_id: str
    route_number: str
    route_name: str
    board_stop_id: str
    board_stop_name: str
    board_lat: Optional[float] = None
    board_lon: Optional[float] = None
    drop_stop_id: str
    drop_stop_name: str
    drop_lat: Optional[float] = None
    drop_lon: Optional[float] = None
    stops_count: int
    arrival_eta_mins: int
    departure_clock: str
    arrival_clock: str
    travel_duration_mins: int
    frequency_mins: Optional[int] = None
    frequency_label: Optional[str] = None
    is_high_frequency: bool = False
    eta_source: DataFreshness
    current_occupancy: Optional[int] = None
    predicted_occupancy: Optional[int] = None  # Boarding-stop estimate
    peak_occupancy: Optional[int] = None  # Highest estimate along this leg
    peak_occupancy_pct: Optional[int] = None
    bus_capacity: int = 60
    occupancy_pct: Optional[int] = None
    crowd_level: CrowdCategory
    crowd_label_text: str
    crowd_source: DataFreshness
    prediction_timestamp: str
    confidence: Optional[float] = None
    high_crowd_warning: Optional[str] = None
    live_vehicles_count: int = 0
    polyline_stops: list[StopPoint] = Field(default_factory=list)


class InterchangeDetail(BaseModel):
    interchange_number: int
    alight_stop_id: str
    alight_stop_name: str
    alight_lat: Optional[float] = None
    alight_lon: Optional[float] = None
    board_stop_id: str
    board_stop_name: str
    board_lat: Optional[float] = None
    board_lon: Optional[float] = None
    from_route_number: str
    to_route_number: str
    first_bus_arrival_clock: str
    connecting_bus_arrival_clock: str
    walking_distance_m: int
    walking_time_mins: int
    waiting_time_mins: int
    transfer_buffer_mins: int
    safety_buffer_mins: int
    is_opposite_side: bool
    pedestrian_accessible: bool
    accessibility_note: str
    connecting_crowd_level: CrowdCategory
    connecting_occupancy: Optional[int] = None


class JourneyStep(BaseModel):
    step_number: int
    step_type: Literal["BOARD", "RIDE", "ALIGHT", "WALK", "ARRIVE"]
    title: str
    detail: str
    route_number: Optional[str] = None
    stop_name: Optional[str] = None
    eta_mins: Optional[int] = None
    crowd_level: Optional[CrowdCategory] = None
    walking_distance_m: Optional[int] = None


class JourneyOption(BaseModel):
    journey_id: str
    route_numbers: list[str]
    route_summary: str
    is_direct: bool
    interchanges_count: int
    first_bus_eta_mins: int
    frequency_mins: Optional[int] = None
    frequency_label: Optional[str] = None
    is_high_frequency: bool = False
    departure_clock: str
    destination_arrival_clock: str
    total_duration_mins: int
    total_waiting_mins: int
    total_walking_m: int
    total_walking_mins: int = 0
    initial_walk_m: int = 0
    final_walk_m: int = 0
    source_lat: Optional[float] = None
    source_lon: Optional[float] = None
    dest_lat: Optional[float] = None
    dest_lon: Optional[float] = None
    peak_occupancy: Optional[int] = None
    peak_occupancy_pct: Optional[int] = None
    overall_crowd_level: CrowdCategory
    has_high_crowd: bool
    high_crowd_warning: Optional[str] = None
    data_freshness: DataFreshness
    confidence: Optional[float] = None
    scores: dict[str, float]
    is_pareto_optimal: bool = False
    badges: list[str] = Field(default_factory=list)
    legs: list[BusLeg]
    interchanges: list[InterchangeDetail] = Field(default_factory=list)
    steps: list[JourneyStep] = Field(default_factory=list)


class LaterBusInfo(BaseModel):
    route_id: str
    route_number: str
    route_name: str
    route_summary: str
    board_stop_name: str
    drop_stop_name: str
    next_arrival_clock: str
    is_direct: bool = True
    interchanges_count: int = 0


class ComparisonTile(BaseModel):
    mode: Literal["fastest", "comfort", "balanced"]
    title: str
    journey_id: Optional[str] = None
    duration_mins: Optional[int] = None
    arrival_eta_mins: Optional[int] = None
    crowd_text: str
    route_summary: Optional[str] = None
    interchanges_count: Optional[int] = None


class JourneyPlanResponse(BaseModel):
    source_stop_id: str
    source_stop_name: str
    destination_stop_id: str
    destination_stop_name: str
    departure_clock: str
    day_of_week: int
    priority: str
    total_options: int
    crowd_counts: dict[str, int]
    comparison_summary: list[ComparisonTile]
    options: list[JourneyOption]
    later_buses: list[LaterBusInfo] = Field(default_factory=list)
    insight_context_id: Optional[str] = None
    insight_questions: list[InsightQuestion] = Field(default_factory=list)
