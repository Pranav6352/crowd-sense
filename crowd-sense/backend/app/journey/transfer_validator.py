import math


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return int(round(2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))))


def validate_transfer_connection(
    alight_stop: dict,
    board_stop: dict,
    first_bus_arrival_secs: int,
    connecting_bus_arrival_secs: int,
    max_walking_distance_m: int = 400,
    min_safety_buffer_mins: int = 2,
    max_transfer_wait_mins: int = 35,
) -> dict:
    """
    Validate physical and temporal feasibility of a bus-to-bus interchange:
    Transfer Buffer = Connecting Bus Arrival Time - First Bus Arrival Time - Walking Time.
    Rejects connections that are too tight (< min_safety_buffer_mins) or have
    excessive layovers (> max_transfer_wait_mins).
    """
    a_id = str(alight_stop.get("stop_id", ""))
    b_id = str(board_stop.get("stop_id", ""))

    a_lat, a_lon = alight_stop.get("lat"), alight_stop.get("lon")
    b_lat, b_lon = board_stop.get("lat"), board_stop.get("lon")

    if a_id == b_id:
        walk_m = 15
        is_opposite = False
    elif a_lat is not None and a_lon is not None and b_lat is not None and b_lon is not None:
        walk_m = haversine_meters(float(a_lat), float(a_lon), float(b_lat), float(b_lon))
        is_opposite = walk_m >= 35
    else:
        return {
            "is_valid": False,
            "reason": "Missing stop coordinates for pedestrian transfer validation",
            "walking_distance_m": 9999,
            "walking_time_mins": 99,
            "waiting_time_mins": 0,
            "transfer_buffer_mins": -99,
            "is_opposite_side": False,
            "pedestrian_accessible": False,
            "accessibility_note": "Unverified pedestrian path",
        }

    if walk_m > max_walking_distance_m:
        return {
            "is_valid": False,
            "reason": f"Walking distance {walk_m}m exceeds limit {max_walking_distance_m}m",
            "walking_distance_m": walk_m,
            "walking_time_mins": math.ceil(walk_m / 75.0),
            "waiting_time_mins": 0,
            "transfer_buffer_mins": -99,
            "is_opposite_side": is_opposite,
            "pedestrian_accessible": False,
            "accessibility_note": f"Too far ({walk_m}m walk)",
        }

    crossing_mins = 1 if is_opposite else 0
    walk_mins = max(1, math.ceil(walk_m / 75.0) + crossing_mins)

    raw_gap_mins = round((connecting_bus_arrival_secs - first_bus_arrival_secs) / 60.0)
    transfer_buffer_mins = raw_gap_mins - walk_mins
    wait_mins = max(0, transfer_buffer_mins)

    if transfer_buffer_mins < min_safety_buffer_mins:
        return {
            "is_valid": False,
            "reason": (
                f"Connecting bus arrives too early (buffer {transfer_buffer_mins}m < "
                f"required {min_safety_buffer_mins}m safety margin)"
            ),
            "walking_distance_m": walk_m,
            "walking_time_mins": walk_mins,
            "waiting_time_mins": wait_mins,
            "transfer_buffer_mins": transfer_buffer_mins,
            "is_opposite_side": is_opposite,
            "pedestrian_accessible": True,
            "accessibility_note": "Connection window too tight",
        }

    if wait_mins > max_transfer_wait_mins:
        return {
            "is_valid": False,
            "reason": f"Transfer wait {wait_mins}m exceeds {max_transfer_wait_mins}m maximum",
            "walking_distance_m": walk_m,
            "walking_time_mins": walk_mins,
            "waiting_time_mins": wait_mins,
            "transfer_buffer_mins": transfer_buffer_mins,
            "is_opposite_side": is_opposite,
            "pedestrian_accessible": True,
            "accessibility_note": "Excessive layover wait",
        }

    if a_id == b_id:
        acc_note = "Same bus bay — direct platform transfer"
    elif is_opposite and walk_m <= 140:
        acc_note = f"Opposite-side / adjacent bay ({walk_m}m walk via road crossing)"
    else:
        acc_note = f"Connected interchange bay ({walk_m}m footpath walk)"

    return {
        "is_valid": True,
        "reason": "Valid connection",
        "walking_distance_m": walk_m,
        "walking_time_mins": walk_mins,
        "waiting_time_mins": wait_mins,
        "transfer_buffer_mins": transfer_buffer_mins,
        "is_opposite_side": is_opposite,
        "pedestrian_accessible": True,
        "accessibility_note": acc_note,
    }