from .journey_models import ComparisonTile, CrowdCategory, JourneyOption

MAX_TRAVEL_MINS = 180      # Ignore journeys with > 3 hours total travelling time
MAX_JOURNEY_RESULTS = 20   # Return at most 20 journey results

PRIORITY_WEIGHTS = {
    "fastest": {
        "duration": 0.60,
        "crowd": 0.10,
        "wait": 0.18,
        "interchange": 0.08,
        "walk": 0.04,
    },
    "least_crowded": {
        "duration": 0.18,
        "crowd": 0.56,
        "wait": 0.12,
        "interchange": 0.08,
        "walk": 0.06,
    },
    "balanced": {
        "duration": 0.34,
        "crowd": 0.32,
        "wait": 0.14,
        "interchange": 0.12,
        "walk": 0.08,
    },
}


def mark_pareto_frontier(options: list[JourneyOption]) -> None:
    for i, a in enumerate(options):
        a_dur = a.total_duration_mins
        a_occ = a.peak_occupancy_pct if a.peak_occupancy_pct is not None else 50
        a_ix = a.interchanges_count
        dominated = False
        for j, b in enumerate(options):
            if i == j:
                continue
            b_dur = b.total_duration_mins
            b_occ = b.peak_occupancy_pct if b.peak_occupancy_pct is not None else 50
            b_ix = b.interchanges_count

            if (
                b_dur <= a_dur
                and b_occ <= a_occ
                and b_ix <= a_ix
                and (b_dur < a_dur or b_occ < a_occ or b_ix < a_ix)
            ):
                dominated = True
                break
        a.is_pareto_optimal = not dominated


def rank_and_summarize_journeys(
    options: list[JourneyOption],
    priority: str = "balanced",
    show_high_crowd: bool = True,
) -> tuple[list[JourneyOption], list[ComparisonTile]]:
    # Exclude all routes with total travelling time > 3 hours (180 mins)
    within_3h = [o for o in options if o.total_duration_mins <= MAX_TRAVEL_MINS]
    filtered = within_3h if show_high_crowd else [o for o in within_3h if not o.has_high_crowd]

    if not filtered:
        return [], [
            ComparisonTile(mode="fastest", title="Fastest", crowd_text="No routes"),
            ComparisonTile(mode="comfort", title="Comfort", crowd_text="No routes"),
            ComparisonTile(mode="balanced", title="Balanced", crowd_text="No routes"),
        ]

    min_dur = min(o.total_duration_mins for o in filtered)
    max_dur = max(o.total_duration_mins for o in filtered)
    dur_span = max(1, max_dur - min_dur)

    min_eta = min(o.first_bus_eta_mins for o in filtered)
    max_eta = max(o.first_bus_eta_mins for o in filtered)
    eta_span = max(1, max_eta - min_eta)

    for opt in filtered:
        norm_dur = (opt.total_duration_mins - min_dur) / dur_span
        occ_val = opt.peak_occupancy_pct if opt.peak_occupancy_pct is not None else 50
        norm_crowd = max(0.0, min(1.0, occ_val / 100.0))
        norm_wait = (opt.first_bus_eta_mins - min_eta) / eta_span
        norm_ix = min(1.0, opt.interchanges_count / 2.0)
        norm_walk = min(1.0, opt.total_walking_m / 400.0)

        for mode_name, w in PRIORITY_WEIGHTS.items():
            cost = (
                w["duration"] * norm_dur
                + w["crowd"] * norm_crowd
                + w["wait"] * norm_wait
                + w["interchange"] * norm_ix
                + w["walk"] * norm_walk
            )
            opt.scores[mode_name] = round((1.0 - cost) * 100.0, 2)

    mark_pareto_frontier(filtered)

    best_fastest = min(filtered, key=lambda o: (o.total_duration_mins, o.first_bus_eta_mins))
    best_comfort = min(
        filtered,
        key=lambda o: (
            o.peak_occupancy_pct if o.peak_occupancy_pct is not None else 55,
            o.total_duration_mins,
        ),
    )

    distinct_balanced_pool = [
        o
        for o in filtered
        if o.journey_id not in {best_fastest.journey_id, best_comfort.journey_id}
    ]
    balanced_candidates = distinct_balanced_pool if distinct_balanced_pool else filtered
    best_balanced = max(balanced_candidates, key=lambda o: o.scores.get("balanced", 0.0))

    fewest_ix = min(filtered, key=lambda o: (o.interchanges_count, o.total_duration_mins))

    for opt in filtered:
        badges: list[str] = []
        if opt.journey_id == best_fastest.journey_id:
            badges.append("FASTEST")
        if opt.journey_id == best_comfort.journey_id:
            badges.append("LEAST CROWDED")
        if opt.journey_id == best_balanced.journey_id:
            badges.append("BALANCED")
        if opt.is_direct:
            badges.append("DIRECT ROUTE")
        elif opt.interchanges_count == fewest_ix.interchanges_count:
            badges.append("FEWEST INTERCHANGES")
        opt.badges = badges

    active_mode = priority if priority in PRIORITY_WEIGHTS else "balanced"
    filtered.sort(key=lambda o: (-o.scores.get(active_mode, 0.0), o.total_duration_mins))

    # Cap results to at most 20 while preserving summary tile routes & crowd diversity
    if len(filtered) > MAX_JOURNEY_RESULTS:
        must_keep_ids = {
            best_fastest.journey_id,
            best_comfort.journey_id,
            best_balanced.journey_id,
        }
        selected = list(filtered[:MAX_JOURNEY_RESULTS])
        selected_ids = {o.journey_id for o in selected}

        for req_opt in (best_fastest, best_comfort, best_balanced):
            if req_opt.journey_id not in selected_ids:
                for rev_i in range(len(selected) - 1, -1, -1):
                    if selected[rev_i].journey_id not in must_keep_ids:
                        selected_ids.remove(selected[rev_i].journey_id)
                        selected[rev_i] = req_opt
                        selected_ids.add(req_opt.journey_id)
                        break

        # Keep at least one representative of LOW, MODERATE, and HIGH crowd if present
        for crowd_tier in (CrowdCategory.LOW, CrowdCategory.MODERATE, CrowdCategory.HIGH):
            if not any(o.overall_crowd_level == crowd_tier for o in selected):
                cand = next((o for o in filtered if o.overall_crowd_level == crowd_tier), None)
                if cand and cand.journey_id not in selected_ids:
                    for rev_i in range(len(selected) - 1, -1, -1):
                        if selected[rev_i].journey_id not in must_keep_ids:
                            selected_ids.remove(selected[rev_i].journey_id)
                            selected[rev_i] = cand
                            selected_ids.add(cand.journey_id)
                            break

        selected.sort(key=lambda o: (-o.scores.get(active_mode, 0.0), o.total_duration_mins))
        capped_options = selected[:MAX_JOURNEY_RESULTS]
    else:
        capped_options = filtered

    def _crowd_label(c: CrowdCategory) -> str:
        if c == CrowdCategory.LOW:
            return "Low crowd"
        if c == CrowdCategory.MODERATE:
            return "Moderate crowd"
        if c == CrowdCategory.HIGH:
            return "High crowd"
        return "Crowd N/A"

    summary_tiles = [
        ComparisonTile(
            mode="fastest",
            title="Fastest",
            journey_id=best_fastest.journey_id,
            duration_mins=best_fastest.total_duration_mins,
            arrival_eta_mins=best_fastest.first_bus_eta_mins,
            crowd_text=_crowd_label(best_fastest.overall_crowd_level),
            route_summary=best_fastest.route_summary,
            interchanges_count=best_fastest.interchanges_count,
        ),
        ComparisonTile(
            mode="comfort",
            title="Comfort",
            journey_id=best_comfort.journey_id,
            duration_mins=best_comfort.total_duration_mins,
            arrival_eta_mins=best_comfort.first_bus_eta_mins,
            crowd_text=_crowd_label(best_comfort.overall_crowd_level),
            route_summary=best_comfort.route_summary,
            interchanges_count=best_comfort.interchanges_count,
        ),
        ComparisonTile(
            mode="balanced",
            title="Balanced",
            journey_id=best_balanced.journey_id,
            duration_mins=best_balanced.total_duration_mins,
            arrival_eta_mins=best_balanced.first_bus_eta_mins,
            crowd_text=_crowd_label(best_balanced.overall_crowd_level),
            route_summary=best_balanced.route_summary,
            interchanges_count=best_balanced.interchanges_count,
        ),
    ]

    return capped_options, summary_tiles