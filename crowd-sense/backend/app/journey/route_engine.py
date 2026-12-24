import re
import sqlite3
from typing import Optional
from .transfer_validator import haversine_meters

# Common Hyderabad transit hub & locality aliases
STOP_ALIASES = {
    "lb nagar": "l b nagar",
    "lbnagar": "l b nagar",
    "hitech city": "hi tech city",
    "hi-tech city": "hi tech city",
    "mgbs": "mahatma gandhi bus station",
    "imlibun": "mgbs",
    "jbs": "jubilee bus station",
    "kphb": "kukatpally",
    "dsnr": "dilsukhnagar",
    "secbad": "secunderabad",
    "secunderabad station": "secunderabad",
    "afzal gunj": "afzalgunj",
    "mehdipatnam": "mehadipatnam",
}

CORRIDOR_KEYWORDS = {
    "Begumpet / Punjagutta": ("begumpet", "punjagutta", "paradise", "prakash nagar"),
    "Banjara Hills": ("banjara", "road no", "gvk", "care hospital"),
    "Tank Bund / Hussain Sagar": ("tank bund", "secretariat", "boats club", "kavadiguda"),
    "Lakdikapul / Khairatabad": ("lakdikapul", "lakdikapool", "khairatabad", "nmdc"),
    "Koti / CBS": ("koti", "cbs", "abids", "afzalgunj", "nampally"),
    "Tolichowki / Mehdipatnam": ("toli chowki", "tolichowki", "nanal nagar", "mehdipatnam", "mehadipatnam"),
}


def classify_corridor(segment_stops: list[dict]) -> str:
    joined = " ".join((s.get("stop_name") or "").lower() for s in segment_stops)
    hits = [label for label, kws in CORRIDOR_KEYWORDS.items() if any(k in joined for k in kws)]
    return " -> ".join(hits[:2]) if hits else "Direct / Mixed"


def _norm(text: str) -> str:
    cleaned = re.sub(r"[.\-'\"/(),]+", " ", (text or "").strip().lower())
    cleaned = " ".join(cleaned.split())
    return STOP_ALIASES.get(cleaned, cleaned)


def _sql_norm_expr(col_name: str) -> str:
    return (
        f"LOWER(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE({col_name}, '.', ' '), '-', ' '), '''', ''), '/', ' '), '  ', ' '))"
    )


def _collapse_consecutive_stops(segment_stops: list[dict]) -> list[dict]:
    deduped: list[dict] = []
    for item in segment_stops:
        sid = str(item.get("stop_id", "")).strip()
        if not deduped or str(deduped[-1].get("stop_id", "")).strip() != sid:
            deduped.append(item)
    return deduped


def resolve_stop_group(conn: sqlite3.Connection, stop_id_or_name: str) -> tuple[Optional[dict], list[dict]]:
    """
    Resolve any Hyderabad stop ID or stop name (handling dots, hyphens, abbreviations,
    and aliases like LB Nagar / L.B. Nagar, Hitech City / Hi-Tech City, MGBS, JBS),
    plus all sibling bays and adjacent station-complex bays within 350m.
    """
    raw = str(stop_id_or_name).strip()
    row = conn.execute(
        """
        SELECT
            CAST(stop_id AS TEXT) AS stop_id,
            stop_name,
            CAST(stop_lat AS REAL) AS lat,
            CAST(stop_lon AS REAL) AS lon,
            COALESCE(route_count, 5) AS route_count,
            COALESCE(hub_score, 0.3) AS hub_score
        FROM stops
        WHERE CAST(stop_id AS TEXT) = ?
        LIMIT 1
        """,
        (raw,),
    ).fetchone()

    if not row:
        norm_q = _norm(raw)
        norm_col = _sql_norm_expr("stop_name")
        tokens = [t for t in norm_q.split() if len(t) >= 2]

        # 1) Exact or substring match on normalized stop_name
        row = conn.execute(
            f"""
            SELECT
                CAST(stop_id AS TEXT) AS stop_id,
                stop_name,
                CAST(stop_lat AS REAL) AS lat,
                CAST(stop_lon AS REAL) AS lon,
                COALESCE(route_count, 5) AS route_count,
                COALESCE(hub_score, 0.3) AS hub_score
            FROM stops
            WHERE {norm_col} LIKE ? OR LOWER(stop_name) LIKE ?
            ORDER BY
                CASE WHEN TRIM({norm_col}) = ? THEN 0 ELSE 1 END,
                COALESCE(route_count, 0) DESC
            LIMIT 1
            """,
            (f"%{norm_q}%", f"%{raw.lower()}%", norm_q),
        ).fetchone()

        # 2) Multi-token AND match (e.g. "LB Nagar" -> "%l%" AND "%b%" AND "%nagar%")
        if not row and tokens:
            where_clauses = " AND ".join(f"{norm_col} LIKE ?" for _ in tokens)
            params = [f"%{t}%" for t in tokens]
            row = conn.execute(
                f"""
                SELECT
                    CAST(stop_id AS TEXT) AS stop_id,
                    stop_name,
                    CAST(stop_lat AS REAL) AS lat,
                    CAST(stop_lon AS REAL) AS lon,
                    COALESCE(route_count, 5) AS route_count,
                    COALESCE(hub_score, 0.3) AS hub_score
                FROM stops
                WHERE {where_clauses}
                ORDER BY COALESCE(route_count, 0) DESC
                LIMIT 1
                """,
                tuple(params),
            ).fetchone()

    if not row:
        return None, []

    primary = dict(row)
    primary["walk_from_primary_m"] = 0
    primary["walk_to_primary_m"] = 0

    target_norm = _norm(primary["stop_name"])
    lat0, lon0 = primary.get("lat"), primary.get("lon")
    norm_col = _sql_norm_expr("stop_name")

    sib_rows = conn.execute(
        f"""
        SELECT
            CAST(stop_id AS TEXT) AS stop_id,
            stop_name,
            CAST(stop_lat AS REAL) AS lat,
            CAST(stop_lon AS REAL) AS lon,
            COALESCE(route_count, 5) AS route_count,
            COALESCE(hub_score, 0.3) AS hub_score
        FROM stops
        WHERE TRIM({norm_col}) = ? OR LOWER(TRIM(stop_name)) = ?
        LIMIT 20
        """,
        (target_norm, primary["stop_name"].strip().lower()),
    ).fetchall()

    bays = [primary]
    seen_ids = {primary["stop_id"]}
    for sr in sib_rows:
        sd = dict(sr)
        if sd["stop_id"] in seen_ids:
            continue
        if lat0 is not None and lon0 is not None and sd.get("lat") is not None and sd.get("lon") is not None:
            dist_m = haversine_meters(float(lat0), float(lon0), float(sd["lat"]), float(sd["lon"]))
            if dist_m <= 600:
                sd["walk_from_primary_m"] = dist_m
                sd["walk_to_primary_m"] = dist_m
                seen_ids.add(sd["stop_id"])
                bays.append(sd)
        else:
            sd["walk_from_primary_m"] = 0
            sd["walk_to_primary_m"] = 0
            seen_ids.add(sd["stop_id"])
            bays.append(sd)

    # Include adjacent bays within 350m inside the same station complex
    if lat0 is not None and lon0 is not None:
        deg_pad = 0.0035
        complex_rows = conn.execute(
            """
            SELECT
                CAST(stop_id AS TEXT) AS stop_id,
                stop_name,
                CAST(stop_lat AS REAL) AS lat,
                CAST(stop_lon AS REAL) AS lon,
                COALESCE(route_count, 5) AS route_count,
                COALESCE(hub_score, 0.3) AS hub_score
            FROM stops
            WHERE stop_lat IS NOT NULL AND stop_lon IS NOT NULL
              AND CAST(stop_lat AS REAL) BETWEEN ? AND ?
              AND CAST(stop_lon AS REAL) BETWEEN ? AND ?
            ORDER BY COALESCE(route_count, 0) DESC
            LIMIT 25
            """,
            (float(lat0) - deg_pad, float(lat0) + deg_pad, float(lon0) - deg_pad, float(lon0) + deg_pad),
        ).fetchall()

        for cr in complex_rows:
            cd = dict(cr)
            if cd["stop_id"] in seen_ids:
                continue
            dist_m = haversine_meters(float(lat0), float(lon0), float(cd["lat"]), float(cd["lon"]))
            if dist_m <= 350:
                cd["walk_from_primary_m"] = dist_m
                cd["walk_to_primary_m"] = dist_m
                seen_ids.add(cd["stop_id"])
                bays.append(cd)

    return primary, bays


def _is_too_close_to_endpoints(
    stop_obj: dict,
    src_bays: list[dict],
    dst_bays: list[dict],
    min_dist_m: int = 450,
) -> bool:
    sid = stop_obj.get("stop_id")
    if any(b.get("stop_id") == sid for b in src_bays) or any(b.get("stop_id") == sid for b in dst_bays):
        return True

    lat, lon = stop_obj.get("lat"), stop_obj.get("lon")
    if lat is None or lon is None:
        return False

    for b in src_bays + dst_bays:
        if b.get("lat") is not None and b.get("lon") is not None:
            if haversine_meters(float(lat), float(lon), float(b["lat"]), float(b["lon"])) <= min_dist_m:
                return True
    return False


def discover_candidate_paths(
    conn: sqlite3.Connection,
    src_bays: list[dict],
    dst_bays: list[dict],
    max_interchanges: int = 2,
    max_walking_distance_m: int = 400,
) -> list[list[dict]]:
    """
    City-wide multi-route discovery across all Hyderabad stops and routes:
    - Evaluates UP & DOWN representative trips per route.
    - Collapses consecutive duplicate stops so leg lengths stay accurate.
    - Tags each leg with a corridor signature to preserve distinct corridors.
    - Discovers direct (0), 1-interchange, and 2-interchange paths.
    """
    if not src_bays or not dst_bays:
        return []

    src_map = {b["stop_id"]: b for b in src_bays}
    dst_map = {b["stop_id"]: b for b in dst_bays}
    src_ids = list(src_map.keys())
    dst_ids = list(dst_map.keys())

    route_cols = {r["name"] for r in conn.execute("PRAGMA table_info(routes)").fetchall()}
    label_expr = (
        "COALESCE(route_short_name, route_long_name, route_id)"
        if "route_short_name" in route_cols
        else "COALESCE(route_long_name, route_id)"
    )

    route_meta: dict[str, dict] = {}
    for r in conn.execute(f"SELECT route_id, {label_expr} AS route_label, route_long_name FROM routes").fetchall():
        rd = dict(r)
        rid = str(rd.get("route_id", "")).strip()
        rnum = str(rd.get("route_label") or rid).strip()
        rname = str(rd.get("route_long_name") or f"TGSRTC Route {rnum}").strip()
        route_meta[rid] = {"route_id": rid, "route_number": rnum, "route_name": rname}

    src_ph = ",".join("?" * len(src_ids))
    dst_ph = ",".join("?" * len(dst_ids))

    src_hits = conn.execute(
        f"""
        SELECT CAST(st.trip_id AS TEXT) AS trip_id, CAST(st.stop_id AS TEXT) AS stop_id,
               CAST(st.stop_sequence AS INTEGER) AS seq, CAST(t.route_id AS TEXT) AS route_id
        FROM stop_times st
        JOIN trips t ON st.trip_id = t.trip_id
        WHERE CAST(st.stop_id AS TEXT) IN ({src_ph})
        """,
        tuple(src_ids),
    ).fetchall()

    dst_hits = conn.execute(
        f"""
        SELECT CAST(st.trip_id AS TEXT) AS trip_id, CAST(st.stop_id AS TEXT) AS stop_id,
               CAST(st.stop_sequence AS INTEGER) AS seq, CAST(t.route_id AS TEXT) AS route_id
        FROM stop_times st
        JOIN trips t ON st.trip_id = t.trip_id
        WHERE CAST(st.stop_id AS TEXT) IN ({dst_ph})
        """,
        tuple(dst_ids),
    ).fetchall()

    src_by_trip: dict[str, list[dict]] = {}
    for r in src_hits:
        src_by_trip.setdefault(r["trip_id"], []).append(dict(r))

    dst_by_trip: dict[str, list[dict]] = {}
    for r in dst_hits:
        dst_by_trip.setdefault(r["trip_id"], []).append(dict(r))

    needed_trips: set[str] = set()
    src_trips_by_route: dict[str, list[dict]] = {}
    for tid, hits in src_by_trip.items():
        rid = hits[0]["route_id"]
        best_hit = min(
            hits,
            key=lambda x: (int(src_map[x["stop_id"]].get("walk_from_primary_m") or 0), x["seq"]),
        )
        src_trips_by_route.setdefault(rid, []).append(best_hit)

    src_rep_list: list[dict] = []
    for rid, cand_hits in src_trips_by_route.items():
        cand_hits.sort(key=lambda x: x["seq"])
        picked = [cand_hits[0]]
        if len(cand_hits) > 1 and cand_hits[-1]["trip_id"] != cand_hits[0]["trip_id"]:
            picked.append(cand_hits[-1])
        for p in picked:
            src_rep_list.append(p)
            needed_trips.add(p["trip_id"])

    dst_trips_by_route: dict[str, list[dict]] = {}
    for tid, hits in dst_by_trip.items():
        rid = hits[0]["route_id"]
        best_hit = min(
            hits,
            key=lambda x: (int(dst_map[x["stop_id"]].get("walk_to_primary_m") or 0), -x["seq"]),
        )
        dst_trips_by_route.setdefault(rid, []).append(best_hit)

    dst_rep_list: list[dict] = []
    for rid, cand_hits in dst_trips_by_route.items():
        cand_hits.sort(key=lambda x: x["seq"])
        picked = [cand_hits[-1]]
        if len(cand_hits) > 1 and cand_hits[0]["trip_id"] != cand_hits[-1]["trip_id"]:
            picked.append(cand_hits[0])
        for p in picked:
            dst_rep_list.append(p)
            needed_trips.add(p["trip_id"])

    common_tids = set(src_by_trip.keys()) & set(dst_by_trip.keys())
    best_direct_by_pair: dict[
        tuple[str, str, str], tuple[tuple[int, int, int], str, str, str, str, bool]
    ] = {}
    for tid in common_tids:
        for sh in src_by_trip[tid]:
            for dh in dst_by_trip[tid]:
                if sh["stop_id"] == dh["stop_id"]:
                    continue
                diff = dh["seq"] - sh["seq"]
                if diff == 0:
                    continue
                rid = sh["route_id"]
                is_rev = diff < 0
                src_walk = int(src_map[sh["stop_id"]].get("walk_from_primary_m") or 0)
                dst_walk = int(dst_map[dh["stop_id"]].get("walk_to_primary_m") or 0)
                walk_tier = (1 if src_walk >= 35 else 0) + (1 if dst_walk >= 35 else 0)
                rank = (1 if is_rev else 0, walk_tier, abs(diff))
                pair_key = (rid, sh["stop_id"], dh["stop_id"])
                candidate = (rank, rid, tid, sh["stop_id"], dh["stop_id"], is_rev)
                existing = best_direct_by_pair.get(pair_key)
                # The first hash-set iteration may be a reverse trip. Prefer
                # the forward scheduled trip, with a stable tie-break by ID.
                if existing is None or candidate < existing:
                    best_direct_by_pair[pair_key] = candidate

    direct_candidates = list(best_direct_by_pair.values())
    needed_trips.update(candidate[2] for candidate in direct_candidates)

    trip_stops: dict[str, list[dict]] = {}
    trip_list = list(needed_trips)
    for i in range(0, len(trip_list), 200):
        chunk = trip_list[i : i + 200]
        t_ph = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"""
            SELECT CAST(st.trip_id AS TEXT) AS trip_id, CAST(st.stop_sequence AS INTEGER) AS seq,
                   st.arrival_time, CAST(s.stop_id AS TEXT) AS stop_id, s.stop_name,
                   CAST(s.stop_lat AS REAL) AS lat, CAST(s.stop_lon AS REAL) AS lon,
                   COALESCE(s.route_count, 5) AS route_count, COALESCE(s.hub_score, 0.3) AS hub_score
            FROM stop_times st
            JOIN stops s ON st.stop_id = s.stop_id
            WHERE CAST(st.trip_id AS TEXT) IN ({t_ph})
            ORDER BY st.trip_id, seq ASC
            """,
            tuple(chunk),
        ).fetchall()
        for r in rows:
            trip_stops.setdefault(r["trip_id"], []).append(dict(r))

    for tid, seq_list in list(trip_stops.items()):
        trip_stops[tid] = _collapse_consecutive_stops(seq_list)

    def slice_trip_segment(tid: str, b_sid: str, d_sid: str) -> list[dict]:
        seq_list = trip_stops.get(tid, [])
        b_idx = next((idx for idx, s in enumerate(seq_list) if s["stop_id"] == b_sid), None)
        d_idx = next((idx for idx, s in enumerate(seq_list) if s["stop_id"] == d_sid), None)
        if b_idx is None or d_idx is None or b_idx == d_idx:
            return []
        # Calculate progress against the complete representative trip, not
        # just the passenger's selected segment. Preserve the travel direction.
        step = 1 if b_idx < d_idx else -1
        last_idx = len(seq_list) - 1
        seg = []
        for i in range(b_idx, d_idx + step, step):
            stop = dict(seq_list[i])
            position = i if step == 1 else last_idx - i
            stop["stop_progress"] = position / last_idx
            seg.append(stop)

        if seg[0]["stop_id"] in src_map:
            seg[0]["walk_from_primary_m"] = src_map[seg[0]["stop_id"]].get("walk_from_primary_m", 0)
        if seg[-1]["stop_id"] in dst_map:
            seg[-1]["walk_to_primary_m"] = dst_map[seg[-1]["stop_id"]].get("walk_to_primary_m", 0)

        seg = _collapse_consecutive_stops(seg)
        return seg if len(seg) >= 2 else []

    candidate_journeys: list[list[dict]] = []
    seen_signatures: set[tuple] = set()

    # 1. DIRECT ROUTES (0 BUS INTERCHANGES) — keep up to 2 distinct corridors per route_id
    direct_route_ids: set[str] = set()
    corridor_counts: dict[str, int] = {}
    for _, rid, tid, b_sid, d_sid, _ in sorted(direct_candidates, key=lambda x: x[0]):
        seg = slice_trip_segment(tid, b_sid, d_sid)
        if len(seg) < 2:
            continue
        corridor = classify_corridor(seg)
        sig = ((rid,), b_sid, corridor, d_sid)
        if sig in seen_signatures:
            continue
        if corridor_counts.get(corridor, 0) >= 12 and len(candidate_journeys) >= 12:
            continue
        seen_signatures.add(sig)
        corridor_counts[corridor] = corridor_counts.get(corridor, 0) + 1
        direct_route_ids.add(rid)
        rm = route_meta.get(rid, {"route_id": rid, "route_number": rid, "route_name": f"Route {rid}"})
        candidate_journeys.append([
            {
                "route_id": rid,
                "route_number": rm["route_number"],
                "route_name": rm["route_name"],
                "corridor": corridor,
                "board_stop": seg[0],
                "drop_stop": seg[-1],
                "segment_stops": seg,
            }
        ])

    if max_interchanges == 0:
        return candidate_journeys

    # 2. ONE-INTERCHANGE ROUTES (2 LEGS)
    leg1_by_mid: dict[str, list[dict]] = {}
    for hit in src_rep_list:
        rid = hit["route_id"]
        if rid in direct_route_ids:
            continue
        seq_list = trip_stops.get(hit["trip_id"], [])
        b_idx = next((idx for idx, s in enumerate(seq_list) if s["stop_id"] == hit["stop_id"]), None)
        if b_idx is None:
            continue

        reachable = seq_list[b_idx + 1 : b_idx + 120]
        if len(reachable) < 4:
            reachable = reachable + list(reversed(seq_list[max(0, b_idx - 120) : b_idx]))

        rm = route_meta.get(rid, {"route_id": rid, "route_number": rid, "route_name": f"Route {rid}"})
        for m_stop in reachable:
            if _is_too_close_to_endpoints(m_stop, src_bays, dst_bays):
                continue
            seg = slice_trip_segment(hit["trip_id"], hit["stop_id"], m_stop["stop_id"])
            if len(seg) >= 2:
                existing_rids = {x["route_id"] for x in leg1_by_mid.get(m_stop["stop_id"], [])}
                if rid not in existing_rids:
                    leg1_by_mid.setdefault(m_stop["stop_id"], []).append({
                        "route_id": rid,
                        "route_number": rm["route_number"],
                        "route_name": rm["route_name"],
                        "corridor": classify_corridor(seg),
                        "board_stop": seg[0],
                        "drop_stop": seg[-1],
                        "segment_stops": seg,
                    })

    last_leg_by_mid: dict[str, list[dict]] = {}
    last_leg_grid: dict[tuple[int, int], list[dict]] = {}
    for hit in dst_rep_list:
        rid = hit["route_id"]
        if rid in direct_route_ids:
            continue
        seq_list = trip_stops.get(hit["trip_id"], [])
        d_idx = next((idx for idx, s in enumerate(seq_list) if s["stop_id"] == hit["stop_id"]), None)
        if d_idx is None:
            continue

        preceding = list(reversed(seq_list[max(0, d_idx - 120) : d_idx]))
        if len(preceding) < 4:
            preceding = preceding + seq_list[d_idx + 1 : d_idx + 120]

        rm = route_meta.get(rid, {"route_id": rid, "route_number": rid, "route_name": f"Route {rid}"})
        for m_stop in preceding:
            if _is_too_close_to_endpoints(m_stop, src_bays, dst_bays):
                continue
            seg = slice_trip_segment(hit["trip_id"], m_stop["stop_id"], hit["stop_id"])
            if len(seg) >= 2:
                existing_rids = {x["route_id"] for x in last_leg_by_mid.get(m_stop["stop_id"], [])}
                if rid not in existing_rids:
                    item = {
                        "route_id": rid,
                        "route_number": rm["route_number"],
                        "route_name": rm["route_name"],
                        "corridor": classify_corridor(seg),
                        "board_stop": seg[0],
                        "drop_stop": seg[-1],
                        "segment_stops": seg,
                    }
                    last_leg_by_mid.setdefault(m_stop["stop_id"], []).append(item)
                    if m_stop.get("lat") is not None and m_stop.get("lon") is not None:
                        gx = int(round(float(m_stop["lat"]) * 1000))
                        gy = int(round(float(m_stop["lon"]) * 1000))
                        last_leg_grid.setdefault((gx, gy), []).append(item)

    one_xfer_pairs: list[tuple[int, dict, dict]] = []
    for mid_sid, l1_cands in leg1_by_mid.items():
        sample_stop = l1_cands[0]["drop_stop"]
        matching_l2: list[dict] = list(last_leg_by_mid.get(mid_sid, []))
        seen_l2_rids = {(x["route_id"], x["board_stop"]["stop_id"]) for x in matching_l2}

        if sample_stop.get("lat") is not None and sample_stop.get("lon") is not None:
            lat1, lon1 = float(sample_stop["lat"]), float(sample_stop["lon"])
            gx0, gy0 = int(round(lat1 * 1000)), int(round(lon1 * 1000))
            for dx in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                for dy in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                    for cand2 in last_leg_grid.get((gx0 + dx, gy0 + dy), []):
                        key2 = (cand2["route_id"], cand2["board_stop"]["stop_id"])
                        if key2 in seen_l2_rids:
                            continue
                        dist_m = haversine_meters(
                            lat1, lon1, float(cand2["board_stop"]["lat"]), float(cand2["board_stop"]["lon"])
                        )
                        if dist_m <= max_walking_distance_m:
                            seen_l2_rids.add(key2)
                            matching_l2.append(cand2)

        for l1 in l1_cands[:8]:
            for l2 in matching_l2[:8]:
                if l1["route_id"] == l2["route_id"]:
                    continue
                total_stops = len(l1["segment_stops"]) + len(l2["segment_stops"])
                hub_bonus = min(14, int(sample_stop.get("route_count", 5)) // 12)
                one_xfer_pairs.append((total_stops - hub_bonus, l1, l2))

    one_xfer_pairs.sort(key=lambda x: x[0])
    for _, l1, l2 in one_xfer_pairs[:40]:
        sig = (
            (l1["route_id"], l2["route_id"]),
            l1["board_stop"]["stop_id"],
            (l1["drop_stop"]["stop_id"], l2["board_stop"]["stop_id"], l1["corridor"], l2["corridor"]),
            l2["drop_stop"]["stop_id"],
        )
        if sig not in seen_signatures:
            seen_signatures.add(sig)
            candidate_journeys.append([l1, l2])

    # 3. TWO-INTERCHANGE ROUTES (3 LEGS) ACROSS MAJOR HYDERABAD HUBS
    if max_interchanges >= 2 and leg1_by_mid and last_leg_by_mid:
        hub_rows = conn.execute(
            """
            SELECT CAST(stop_id AS TEXT) AS stop_id
            FROM stops
            ORDER BY COALESCE(route_count, 0) DESC
            LIMIT 60
            """
        ).fetchall()
        major_hub_ids = {r["stop_id"] for r in hub_rows}

        hub_l1: list[dict] = []
        for mid, cands in leg1_by_mid.items():
            if mid in major_hub_ids:
                hub_l1.extend(cands[:2])
        hub_l1 = hub_l1[:14]

        hub_l3: list[dict] = []
        for mid, cands in last_leg_by_mid.items():
            if mid in major_hub_ids:
                hub_l3.extend(cands[:2])
        hub_l3 = hub_l3[:14]

        two_xfer_added = 0
        for l1 in hub_l1:
            for l3 in hub_l3:
                h1_sid = l1["drop_stop"]["stop_id"]
                h2_sid = l3["board_stop"]["stop_id"]
                if h1_sid == h2_sid:
                    continue
                bridge = conn.execute(
                    """
                    SELECT CAST(t.route_id AS TEXT) AS route_id, CAST(st1.trip_id AS TEXT) AS trip_id,
                           ABS(CAST(st2.stop_sequence AS INTEGER) - CAST(st1.stop_sequence AS INTEGER)) AS diff
                    FROM stop_times st1
                    JOIN stop_times st2 ON st1.trip_id = st2.trip_id
                    JOIN trips t ON st1.trip_id = t.trip_id
                    WHERE CAST(st1.stop_id AS TEXT) = ? AND CAST(st2.stop_id AS TEXT) = ?
                      AND CAST(st1.stop_sequence AS INTEGER) != CAST(st2.stop_sequence AS INTEGER)
                    ORDER BY diff ASC
                    LIMIT 1
                    """,
                    (h1_sid, h2_sid),
                ).fetchone()
                if not bridge:
                    continue
                b_rid = bridge["route_id"]
                if b_rid in (l1["route_id"], l3["route_id"]):
                    continue
                b_tid = bridge["trip_id"]
                if b_tid not in trip_stops:
                    b_rows = conn.execute(
                        """
                        SELECT CAST(st.trip_id AS TEXT) AS trip_id, CAST(st.stop_sequence AS INTEGER) AS seq,
                               st.arrival_time, CAST(s.stop_id AS TEXT) AS stop_id, s.stop_name,
                               CAST(s.stop_lat AS REAL) AS lat, CAST(s.stop_lon AS REAL) AS lon,
                               COALESCE(s.route_count, 5) AS route_count, COALESCE(s.hub_score, 0.3) AS hub_score
                        FROM stop_times st
                        JOIN stops s ON st.stop_id = s.stop_id
                        WHERE CAST(st.trip_id AS TEXT) = ?
                        ORDER BY seq ASC
                        """,
                        (b_tid,),
                    ).fetchall()
                    trip_stops[b_tid] = _collapse_consecutive_stops([dict(r) for r in b_rows])

                b_seg = slice_trip_segment(b_tid, h1_sid, h2_sid)
                if len(b_seg) < 2:
                    continue
                rm2 = route_meta.get(b_rid, {"route_id": b_rid, "route_number": b_rid, "route_name": f"Route {b_rid}"})
                l2 = {
                    "route_id": b_rid,
                    "route_number": rm2["route_number"],
                    "route_name": rm2["route_name"],
                    "corridor": classify_corridor(b_seg),
                    "board_stop": b_seg[0],
                    "drop_stop": b_seg[-1],
                    "segment_stops": b_seg,
                }
                sig = (
                    (l1["route_id"], l2["route_id"], l3["route_id"]),
                    l1["board_stop"]["stop_id"],
                    (h1_sid, h2_sid, l1["corridor"], l2["corridor"], l3["corridor"]),
                    l3["drop_stop"]["stop_id"],
                )
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    candidate_journeys.append([l1, l2, l3])
                    two_xfer_added += 1
                    if two_xfer_added >= 10:
                        break
            if two_xfer_added >= 10:
                break

    return candidate_journeys