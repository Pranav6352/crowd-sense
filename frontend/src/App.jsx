import { useEffect, useRef, useState } from "react";
import {
  Search,
  MapPin,
  Clock,
  CheckCircle2,
  ArrowLeft,
  Activity,
  AlertTriangle,
  ThumbsUp,
  Navigation,
  Map as MapIcon,
  LocateFixed,
  RefreshCw,
  Footprints,
  Play,
  Square,
  Bell,
  ShieldAlert,
  Radio,
  ArrowRight,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import JourneyMap from "./components/JourneyMap";
import SmartInsights from "./components/SmartInsights";

const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const HOURS = Array.from({ length: 17 }, (_, i) => i + 6);
const QUICK_HUBS = [
  "Secunderabad",
  "Ameerpet",
  "Malkajgiri",
  "Hitech City",
  "Kukatpally",
  "Mehdipatnam",
  "Uppal",
];

const MAP_TILE_URL = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png";
const MAP_TILE_ATTRIBUTION = "&copy; OpenStreetMap contributors &copy; CARTO";

const CROWD_STYLES = {
  Low: {
    badge: "bg-emerald-50 text-emerald-700 border border-emerald-200",
    bar: "bg-emerald-500",
    hex: "#10B981",
    text: "text-emerald-700",
  },
  Moderate: {
    badge: "bg-amber-50 text-amber-700 border border-amber-200",
    bar: "bg-amber-500",
    hex: "#F59E0B",
    text: "text-amber-700",
  },
  High: {
    badge: "bg-orange-50 text-orange-700 border border-orange-200",
    bar: "bg-orange-500",
    hex: "#EA580C",
    text: "text-orange-700",
  },
  "Very High": {
    badge: "bg-rose-50 text-rose-700 border border-rose-200",
    bar: "bg-rose-500",
    hex: "#E11D48",
    text: "text-rose-700",
  },
  Overcrowded: {
    badge: "bg-red-100 text-red-800 border border-red-300",
    bar: "bg-red-600",
    hex: "#DC2626",
    text: "text-red-800",
  },
  Critical: {
    badge: "bg-purple-100 text-purple-900 border border-purple-300",
    bar: "bg-purple-700",
    hex: "#6D28D9",
    text: "text-purple-900",
  },
  UNKNOWN: {
    badge: "bg-slate-100 text-slate-600 border border-slate-200",
    bar: "bg-slate-400",
    hex: "#64748B",
    text: "text-slate-600",
  },
};

const FEEDBACK_OPTIONS = [
  { value: "empty_bus", label: "Empty" },
  { value: "seats_available", label: "Seats" },
  { value: "mostly_standing", label: "Standing" },
  { value: "very_crowded", label: "Crowded" },
  { value: "footboard_passengers", label: "Footboard" },
  { value: "unable_to_board", label: "No Board" },
];

const LEGACY_CROWD_FALLBACK = {
  empty_bus: "Low",
  seats_available: "Low",
  mostly_standing: "Moderate",
  very_crowded: "High",
  footboard_passengers: "Overcrowded",
  unable_to_board: "Critical",
};

function normalizeTier(level, pct = null) {
  const raw = String(level || "").trim().toLowerCase();
  if (raw === "low") return "Low";
  if (raw === "moderate" || raw === "medium") return "Moderate";
  if (raw === "high") return "High";
  if (raw === "very high" || raw === "very_high") return "Very High";
  if (raw === "overcrowded") return "Overcrowded";
  if (raw === "critical") return "Critical";
  if (typeof pct === "number" && !Number.isNaN(pct)) {
    if (pct >= 140) return "Critical";
    if (pct >= 120) return "Overcrowded";
    if (pct >= 100) return "Very High";
    if (pct >= 75) return "High";
    if (pct >= 40) return "Moderate";
    return "Low";
  }
  return "UNKNOWN";
}

function formatOccupancy(passengers, capacity, occupancyPct) {
  const cap = Number(capacity) > 0 ? Number(capacity) : 60;
  const pax = Number.isFinite(Number(passengers)) ? Math.max(0, Number(passengers)) : 0;
  const pct =
    occupancyPct !== null && occupancyPct !== undefined && !Number.isNaN(Number(occupancyPct))
      ? Number(occupancyPct)
      : Math.round((pax / cap) * 100);
  const barWidth = Math.min(100, Math.max(6, pct));
  return { cap, pax, pct, barWidth };
}

function getOptionOccupancy(opt) {
  const legPcts = (opt?.legs || [])
    .map((l) => l?.occupancy_pct)
    .filter((v) => v !== null && v !== undefined && !Number.isNaN(Number(v)))
    .map(Number);
  const peakPct =
    opt?.peak_occupancy_pct !== null &&
    opt?.peak_occupancy_pct !== undefined &&
    !Number.isNaN(Number(opt.peak_occupancy_pct))
      ? Number(opt.peak_occupancy_pct)
      : legPcts.length > 0
      ? Math.max(...legPcts)
      : null;

  const legPax = (opt?.legs || [])
    .map((l) => l?.predicted_passengers)
    .filter((v) => v !== null && v !== undefined && !Number.isNaN(Number(v)))
    .map(Number);
  const peakPax =
    opt?.peak_passengers !== null && opt?.peak_passengers !== undefined
      ? opt.peak_passengers
      : legPax.length > 0
      ? Math.max(...legPax)
      : 0;

  const cap = opt?.bus_capacity || opt?.legs?.[0]?.bus_capacity || 60;
  const occ = formatOccupancy(peakPax, cap, peakPct);
  const tier = normalizeTier(opt?.overall_crowd_level, occ.pct);
  return { ...occ, tier };
}

function getPrimaryBoardStop(opt) {
  const firstLeg = opt?.legs?.[0];
  return (
    opt?.board_stop_name ||
    firstLeg?.board_stop_name ||
    firstLeg?.stop_name ||
    "Hub Stand"
  );
}

function formatProvenance(item, fallbackSource = "synthetic") {
  const prov = item?.provenance || (item?.active_reports_count > 0 ? "reported" : "estimated");
  const src = item?.data_source || fallbackSource;
  return `${prov} · ${src}`;
}

function formatDuration(mins, compact = false) {
  if (mins === null || mins === undefined || Number.isNaN(Number(mins))) return "—";
  const total = Math.max(0, Math.round(Number(mins)));
  if (total < 60) return compact ? `${total}m` : `${total} min`;
  const hrs = Math.floor(total / 60);
  const rem = total % 60;
  if (compact) return rem > 0 ? `${hrs}h ${rem}m` : `${hrs}h`;
  return rem > 0 ? `${hrs} hr ${rem} min` : `${hrs} hr`;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(id);
  }
}

function smoothCurveCoords(coords, subdivisions = 3) {
  if (!Array.isArray(coords) || coords.length < 3) return coords;
  const result = [coords[0]];
  for (let i = 0; i < coords.length - 1; i++) {
    const p0 = coords[Math.max(0, i - 1)];
    const p1 = coords[i];
    const p2 = coords[i + 1];
    const p3 = coords[Math.min(coords.length - 1, i + 2)];
    for (let step = 1; step <= subdivisions; step++) {
      const t = step / subdivisions;
      const t2 = t * t;
      const t3 = t2 * t;
      const lat =
        0.5 *
        (2 * p1[0] +
          (-p0[0] + p2[0]) * t +
          (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
          (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
      const lon =
        0.5 *
        (2 * p1[1] +
          (-p0[1] + p2[1]) * t +
          (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
          (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
      result.push([lat, lon]);
    }
  }
  return result;
}

export default function App() {
  const now = new Date();
  const jsDayToPython = (now.getDay() + 6) % 7;
  const clampedHour = Math.max(6, Math.min(22, now.getHours()));

  const [activeTab, setActiveTab] = useState("journey");
  const [dayOfWeek, setDayOfWeek] = useState(jsDayToPython);
  const [hour, setHour] = useState(clampedHour);
  const [openMenu, setOpenMenu] = useState(null); // "day" | "hour" | null

  // Stop Search & Live Arrivals
  const [query, setQuery] = useState("Secunderabad");
  const [stops, setStops] = useState([]);
  const [stopFilter, setStopFilter] = useState("ALL");
  const [selectedStop, setSelectedStop] = useState(null);
  const [buses, setBuses] = useState([]);
  const [waitOrBoard, setWaitOrBoard] = useState(null);
  const [loadingBuses, setLoadingBuses] = useState(false);
  const [errorBanner, setErrorBanner] = useState("");

  // Single-bus route map
  const [selectedBus, setSelectedBus] = useState(null);
  const [routeForecast, setRouteForecast] = useState(null);
  const [loadingRouteView, setLoadingRouteView] = useState(false);
  const [activeStopSeq, setActiveStopSeq] = useState(null);

  // Live GPS
  const [liveVehicles, setLiveVehicles] = useState([]);
  const [sharingGps, setSharingGps] = useState(false);
  const gpsWatchIdRef = useRef(null);
  const roadGeometryCacheRef = useRef(new Map());

  const passengerMapContainerRef = useRef(null);
  const passengerLeafletMapRef = useRef(null);
  const passengerLayerRef = useRef(null);
  const liveBusLayerRef = useRef(null);
  const passengerMarkersBySeqRef = useRef({});

  // Journey Planner (supports hub-wide or specific sub-stop/bay selection)
  const [srcQuery, setSrcQuery] = useState("Secunderabad");
  const [dstQuery, setDstQuery] = useState("Mehdipatnam");
  const [srcMatches, setSrcMatches] = useState([]);
  const [dstMatches, setDstMatches] = useState([]);
  const [showSrcDropdown, setShowSrcDropdown] = useState(false);
  const [showDstDropdown, setShowDstDropdown] = useState(false);
  const [selectedSrcStop, setSelectedSrcStop] = useState(null);
  const [selectedDstStop, setSelectedDstStop] = useState(null);
  const [selectedBayFilter, setSelectedBayFilter] = useState("ALL");

  const [departureMode, setDepartureMode] = useState("sidebar");
  const [futureTime, setFutureTime] = useState("09:00");
  const [priority, setPriority] = useState("balanced");
  const [maxInterchanges, setMaxInterchanges] = useState(2);
  const [sortBy, setSortBy] = useState("recommended");

  const [journeyResponse, setJourneyResponse] = useState(null);
  const [loadingJourney, setLoadingJourney] = useState(false);
  const [activeJourney, setActiveJourney] = useState(null);

  // Journey Mode
  const [journeyModeActive, setJourneyModeActive] = useState(false);
  const [activeLegIdx, setActiveLegIdx] = useState(0);
  const [delayOffsetMins, setDelayOffsetMins] = useState(0);
  const [journeyAlert, setJourneyAlert] = useState("");
  const [feedbackToast, setFeedbackToast] = useState("");

  // Operator & Heatmap
  const [busiestStops, setBusiestStops] = useState([]);
  const [hourlyDemand, setHourlyDemand] = useState([]);
  const [heatmapPoints, setHeatmapPoints] = useState([]);
  const [heatmapFilter, setHeatmapFilter] = useState("ALL");
  const [clusterMode, setClusterMode] = useState(true);
  const [mapZoom, setMapZoom] = useState(11);
  const [syncingGtfsRt, setSyncingGtfsRt] = useState(false);
  const [totalFeedbackReports, setTotalFeedbackReports] = useState(0);
  const [metrics, setMetrics] = useState(null);

  const headerPickerRef = useRef(null);
  const mapContainerRef = useRef(null);
  const leafletMapRef = useRef(null);
  const markerLayerRef = useRef(null);

  useEffect(() => {
    if (!openMenu) return;
    const handleClickOutside = (e) => {
      if (headerPickerRef.current && !headerPickerRef.current.contains(e.target)) {
        setOpenMenu(null);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [openMenu]);

  const getRoadSnappedCoords = async (coords, externalSignal = null) => {
    if (!Array.isArray(coords) || coords.length < 2) return coords;
    let waypoints = coords;
    if (coords.length > 10) {
      const step = (coords.length - 1) / 9;
      waypoints = Array.from({ length: 10 }, (_, i) => coords[Math.round(i * step)]);
    }
    const cacheKey = waypoints.map((c) => `${c[0].toFixed(4)},${c[1].toFixed(4)}`).join("|");
    if (roadGeometryCacheRef.current.has(cacheKey)) return roadGeometryCacheRef.current.get(cacheKey);
    const fallback = smoothCurveCoords(coords);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 900);
    if (externalSignal) externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
    try {
      const coordStr = waypoints.map((c) => `${c[1]},${c[0]}`).join(";");
      const res = await fetch(
        `https://router.project-osrm.org/route/v1/driving/${coordStr}?overview=simplified&geometries=geojson`,
        { signal: controller.signal }
      );
      if (res.ok) {
        const data = await res.json();
        const rawCoords = data?.routes?.[0]?.geometry?.coordinates;
        if (Array.isArray(rawCoords) && rawCoords.length >= 2) {
          const snapped = rawCoords.map(([lon, lat]) => [lat, lon]);
          roadGeometryCacheRef.current.set(cacheKey, snapped);
          return snapped;
        }
      }
    } catch {
      if (!externalSignal?.aborted) roadGeometryCacheRef.current.set(cacheKey, fallback);
    } finally {
      clearTimeout(timer);
    }
    return fallback;
  };

  useEffect(() => {
    fetchWithTimeout(`${API_BASE}/health`, {}, 5000)
      .then((res) => res.json())
      .then((data) => {
        setMetrics(data.model_metrics || null);
        setErrorBanner("");
      })
      .catch(() => setErrorBanner("Backend API is offline on port 8000. Start Uvicorn in your backend terminal."));
  }, []);

  useEffect(() => {
    const trimmed = srcQuery.trim();
    if (trimmed.length < 2 || selectedSrcStop?.stop_name === trimmed) return setSrcMatches([]);
    const timer = setTimeout(async () => {
      try {
        const res = await fetchWithTimeout(`${API_BASE}/stops/search?q=${encodeURIComponent(trimmed)}`, {}, 4000);
        if (res.ok) setSrcMatches(await res.json());
      } catch {}
    }, 200);
    return () => clearTimeout(timer);
  }, [srcQuery, selectedSrcStop]);

  useEffect(() => {
    const trimmed = dstQuery.trim();
    if (trimmed.length < 2 || selectedDstStop?.stop_name === trimmed) return setDstMatches([]);
    const timer = setTimeout(async () => {
      try {
        const res = await fetchWithTimeout(`${API_BASE}/stops/search?q=${encodeURIComponent(trimmed)}`, {}, 4000);
        if (res.ok) setDstMatches(await res.json());
      } catch {}
    }, 200);
    return () => clearTimeout(timer);
  }, [dstQuery, selectedDstStop]);

  const stopGpsSharing = () => {
    if (gpsWatchIdRef.current !== null && navigator.geolocation) {
      navigator.geolocation.clearWatch(gpsWatchIdRef.current);
      gpsWatchIdRef.current = null;
    }
    setSharingGps(false);
  };

  const toggleShareLiveGps = (targetRouteId, targetRouteNum) => {
    if (sharingGps) {
      stopGpsSharing();
      setFeedbackToast("Stopped live phone GPS broadcast.");
      setTimeout(() => setFeedbackToast(""), 3000);
      return;
    }
    if (!navigator.geolocation) {
      setFeedbackToast("Geolocation is not supported by this browser.");
      setTimeout(() => setFeedbackToast(""), 3500);
      return;
    }
    setSharingGps(true);
    setFeedbackToast("Broadcasting your live phone GPS onto this bus route...");
    setTimeout(() => setFeedbackToast(""), 3500);

    gpsWatchIdRef.current = navigator.geolocation.watchPosition(
      async (pos) => {
        const rid = targetRouteId || selectedBus?.route_id || activeJourney?.legs?.[0]?.route_id;
        const rnum = targetRouteNum || selectedBus?.route_number || activeJourney?.legs?.[0]?.route_number;
        if (!rid) return;
        const speedKmh = pos.coords.speed ? Math.round(pos.coords.speed * 3.6) : 24;
        try {
          await fetchWithTimeout(`${API_BASE}/telemetry/live`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              route_id: rid,
              lat: pos.coords.latitude,
              lon: pos.coords.longitude,
              speed_kmh: speedKmh,
              bus_label: `Live GPS (${rnum})`,
            }),
          });
          if (selectedBus) fetchLiveVehicles(selectedBus);
        } catch {}
      },
      () => {
        stopGpsSharing();
        setFeedbackToast("Location access denied — showing GTFS schedule/estimated positions.");
        setTimeout(() => setFeedbackToast(""), 3500);
      },
      { enableHighAccuracy: true, maximumAge: 3000, timeout: 10000 }
    );
  };

  useEffect(() => () => stopGpsSharing(), []);

  const handleSearch = async (searchText = query) => {
    if (searchText.trim().length < 2) return;
    setQuery(searchText);
    setStopFilter("ALL");
    stopGpsSharing();
    setSelectedBus(null);
    setRouteForecast(null);
    setErrorBanner("");
    try {
      const res = await fetchWithTimeout(`${API_BASE}/stops/search?q=${encodeURIComponent(searchText)}`);
      const data = await res.json();
      setStops(data);
      if (data.length > 0) loadBusesForStop(data[0]);
      else {
        setSelectedStop(null);
        setBuses([]);
      }
    } catch {
      setErrorBanner("Could not reach backend API. Ensure Uvicorn is running on http://127.0.0.1:8000.");
    }
  };

  const loadBusesForStop = async (stop) => {
    setSelectedStop(stop);
    setLoadingBuses(true);
    setErrorBanner("");
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/routes/by-stop/${encodeURIComponent(stop.stop_id)}?day_of_week=${dayOfWeek}&hour=${hour}`
      );
      const data = await res.json();
      setBuses(data.buses || []);
      setWaitOrBoard(data.wait_or_board || null);
    } catch {
      setBuses([]);
      setErrorBanner("Timed out fetching arrivals. Verify backend terminal is active.");
    } finally {
      setLoadingBuses(false);
    }
  };

  const buildBusQuery = (busObj) => {
    const params = new URLSearchParams({ day_of_week: String(dayOfWeek), hour: String(hour) });
    if (busObj?.board_stop_id) params.set("board_stop_id", busObj.board_stop_id);
    return params.toString();
  };

  const fetchRouteForecastData = async (busObj) => {
    if (!busObj?.route_id) return;
    setLoadingRouteView(true);
    try {
      const qs = buildBusQuery(busObj);
      const res = await fetchWithTimeout(`${API_BASE}/routes/${encodeURIComponent(busObj.route_id)}/forecast?${qs}`);
      if (!res.ok) return setRouteForecast(null);
      const data = await res.json();
      setRouteForecast(data?.route && Array.isArray(data.stops) ? data : null);
    } catch {
      setRouteForecast(null);
    } finally {
      setLoadingRouteView(false);
    }
  };

  const fetchLiveVehicles = async (busObj) => {
    if (!busObj?.route_id) return;
    try {
      const qs = buildBusQuery(busObj);
      const res = await fetchWithTimeout(`${API_BASE}/routes/${encodeURIComponent(busObj.route_id)}/live-buses?${qs}`, {}, 5000);
      if (!res.ok) return;
      const data = await res.json();
      setLiveVehicles(data.vehicles || []);
    } catch {}
  };

  const openBusRouteMap = (busItem) => {
    stopGpsSharing();
    setSelectedBus(busItem);
    setActiveStopSeq(null);
    setRouteForecast(null);
    setLiveVehicles([]);
    Promise.all([fetchRouteForecastData(busItem), fetchLiveVehicles(busItem)]);
  };

  const closeBusRouteMap = () => {
    stopGpsSharing();
    setSelectedBus(null);
    setRouteForecast(null);
    setLiveVehicles([]);
    setActiveStopSeq(null);
  };

  useEffect(() => {
    if (activeTab !== "passenger" || !selectedBus) return;
    const interval = setInterval(() => fetchLiveVehicles(selectedBus), 5000);
    return () => clearInterval(interval);
  }, [activeTab, selectedBus?.route_id, selectedBus?.board_stop_id, dayOfWeek, hour]);

  const handleReportCrowd = async (e, routeId, stopId, category) => {
    if (e) e.stopPropagation();
    const legacyLevel = LEGACY_CROWD_FALLBACK[category] || category;
    try {
      const res = await fetchWithTimeout(`${API_BASE}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          route_id: routeId,
          stop_id: stopId || null,
          report_category: category,
          crowd_level: legacyLevel,
          day_of_week: dayOfWeek,
          hour,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setTotalFeedbackReports(data.total_reports ?? totalFeedbackReports + 1);
        setFeedbackToast(`Reported "${category.replaceAll("_", " ")}" for Bus ${routeId}.`);
        setTimeout(() => setFeedbackToast(""), 3500);
        if (activeTab === "passenger" && selectedStop) loadBusesForStop(selectedStop);
        if (selectedBus && selectedBus.route_id === routeId) {
          fetchRouteForecastData(selectedBus);
          fetchLiveVehicles(selectedBus);
        }
        if (activeTab === "journey" && journeyResponse) {
          executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery, selectedDstStop?.stop_id || dstQuery, delayOffsetMins);
        }
      }
    } catch {}
  };

  const handleSyncGtfsRt = async () => {
    setSyncingGtfsRt(true);
    try {
      const res = await fetchWithTimeout(`${API_BASE}/telemetry/gtfs-rt/sync`, { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        setFeedbackToast(`Synced ${data.ingested_vehicles} vehicles (${data.active_live_vehicles} active).`);
        setTimeout(() => setFeedbackToast(""), 4000);
      }
    } catch {
      setFeedbackToast("Could not sync GTFS-RT feed.");
      setTimeout(() => setFeedbackToast(""), 3500);
    } finally {
      setSyncingGtfsRt(false);
    }
  };

  const executeJourneyPlan = async (
    srcVal = selectedSrcStop?.stop_id || srcQuery.trim(),
    dstVal = selectedDstStop?.stop_id || dstQuery.trim(),
    extraDelayMins = 0,
    overridePriority = priority,
    overrideMaxIx = maxInterchanges,
    overrideDepMode = departureMode
  ) => {
    if (!srcVal || !dstVal) return;
    setLoadingJourney(true);
    setErrorBanner("");
    setShowSrcDropdown(false);
    setShowDstDropdown(false);
    try {
      const depVal =
        overrideDepMode === "now"
          ? "now"
          : overrideDepMode === "future"
          ? futureTime
          : `${String(hour).padStart(2, "0")}:00`;

      const candidateOriginIds =
        !selectedSrcStop && srcMatches.length > 1
          ? srcMatches.slice(0, 6).map((s) => String(s.stop_id))
          : undefined;

      const planRes = await fetchWithTimeout(`${API_BASE}/journey/plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_stop_id: String(srcVal),
          source_stop_ids: candidateOriginIds,
          destination_stop_id: String(dstVal),
          departure_time: depVal,
          day_of_week: dayOfWeek,
          max_interchanges: overrideMaxIx,
          delay_offset_mins: extraDelayMins,
          preferences: {
            priority: overridePriority,
            max_walking_distance_m: 400,
            show_high_crowd: true,
            min_safety_buffer_mins: 2,
          },
        }),
      });

      if (!planRes.ok) {
        const errData = await planRes.json().catch(() => ({}));
        setErrorBanner(errData.detail || "Could not compute journeys for selected stops.");
        setJourneyResponse(null);
        return;
      }
      const data = await planRes.json();
      setJourneyResponse(data);
      setSelectedBayFilter("ALL");
      if (data.options?.length > 0) {
        setActiveJourney((prev) => data.options.find((o) => o.journey_id === prev?.journey_id) || data.options[0]);
      } else {
        setActiveJourney(null);
      }
    } catch {
      setErrorBanner("Failed to reach Journey Planner API on http://127.0.0.1:8000.");
    } finally {
      setLoadingJourney(false);
    }
  };

  const handlePlanJourneySubmit = async (sText = srcQuery, dText = dstQuery) => {
    if (sText.trim().length < 2 || dText.trim().length < 2) return;
    setJourneyModeActive(false);
    setActiveLegIdx(0);
    setDelayOffsetMins(0);
    setJourneyAlert("");
    await executeJourneyPlan(selectedSrcStop?.stop_id || sText.trim(), selectedDstStop?.stop_id || dText.trim(), 0);
  };

  const handleStartJourneyMode = () => {
    if (!heroOption?.legs?.length) return;
    setActiveJourney(heroOption);
    setJourneyModeActive(true);
    setActiveLegIdx(0);
    setDelayOffsetMins(0);
    const firstLeg = heroOption.legs[0];
    setJourneyAlert(
      `Leg 1/${heroOption.legs.length}: Bus ${firstLeg.route_number} from ${getPrimaryBoardStop(heroOption)} → ${firstLeg.drop_stop_name}`
    );
    toggleShareLiveGps(firstLeg.route_id, firstLeg.route_number);
  };

  const handleSimulateDelayRecalculate = async () => {
    const nextDelay = delayOffsetMins + 8;
    setDelayOffsetMins(nextDelay);
    await executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery.trim(), selectedDstStop?.stop_id || dstQuery.trim(), nextDelay);
    setJourneyAlert(`Recalculated with +${nextDelay}m delay.`);
  };

  useEffect(() => {
    handleSearch("Secunderabad");
    executeJourneyPlan("Secunderabad", "Mehdipatnam", 0);
  }, []);

  useEffect(() => {
    if (activeTab === "passenger") {
      if (selectedStop) loadBusesForStop(selectedStop);
      if (selectedBus) fetchRouteForecastData(selectedBus);
    } else if (activeTab === "journey" && journeyResponse) {
      executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery.trim(), selectedDstStop?.stop_id || dstQuery.trim(), delayOffsetMins);
    }
  }, [dayOfWeek, hour]);

  useEffect(() => {
    if (activeTab !== "operator") return;
    fetchWithTimeout(`${API_BASE}/analytics/busiest-stops?day_of_week=${dayOfWeek}&hour=${hour}&limit=25`)
      .then((r) => r.json()).then((d) => setBusiestStops(d.busiest_stops || [])).catch(() => {});
    fetchWithTimeout(`${API_BASE}/analytics/hourly-demand?day_of_week=${dayOfWeek}`)
      .then((r) => r.json()).then((d) => setHourlyDemand(d.hourly_demand || [])).catch(() => {});
    fetchWithTimeout(`${API_BASE}/analytics/heatmap?day_of_week=${dayOfWeek}&hour=${hour}&limit=3500`)
      .then((r) => r.json()).then((d) => {
        setHeatmapPoints(d.points || []);
        setTotalFeedbackReports(d.total_feedback_reports || 0);
      }).catch(() => {});
  }, [activeTab, dayOfWeek, hour]);

  useEffect(() => {
    if (activeTab !== "operator") {
      if (leafletMapRef.current) {
        leafletMapRef.current.remove();
        leafletMapRef.current = null;
        markerLayerRef.current = null;
      }
      return;
    }
    if (!window.L || !mapContainerRef.current) return;
    if (!leafletMapRef.current) {
      const map = window.L.map(mapContainerRef.current, { preferCanvas: true, zoomAnimation: false, fadeAnimation: false }).setView([17.4126, 78.4772], 11);
      window.L.tileLayer(MAP_TILE_URL, {  attribution: MAP_TILE_ATTRIBUTION,  subdomains: "abcd",  maxZoom: 19,}).addTo(map);
      map.on("zoomend", () => setMapZoom(map.getZoom()));
      leafletMapRef.current = map;
      markerLayerRef.current = window.L.layerGroup().addTo(map);
    }
    if (markerLayerRef.current) {
      markerLayerRef.current.clearLayers();
      const filtered =
        heatmapFilter === "OVER"
          ? heatmapPoints.filter((p) => (p.occupancy_pct ?? 0) >= 100 || ["Overcrowded", "Critical"].includes(normalizeTier(p.crowd_level, p.occupancy_pct)))
          : heatmapPoints;

      const drawStop = (p) => {
        const occ = formatOccupancy(p.predicted_passengers, p.bus_capacity || p.intended_capacity, p.occupancy_pct);
        const tier = normalizeTier(p.crowd_level, occ.pct);
        const style = CROWD_STYLES[tier] || CROWD_STYLES.Moderate;
        const radius = Math.max(4, Math.min(12, Math.round((p.route_count || 1) / 30) + 4));
        const circle = window.L.circleMarker([p.lat, p.lon], { radius, fillColor: style.hex, color: "#4C1D95", weight: 1.5, opacity: 0.95, fillOpacity: 0.9 });
        circle.bindPopup(`<b>${p.stop_name}</b><br/>${tier} (${occ.pax}/${occ.cap} · ${occ.pct}%)`);
        circle.addTo(markerLayerRef.current);
      };

      if (clusterMode && mapZoom < 14) {
        const cellSize = mapZoom <= 10 ? 0.032 : mapZoom === 11 ? 0.02 : mapZoom === 12 ? 0.012 : 0.006;
        const buckets = new Map();
        filtered.forEach((p) => {
          const key = `${Math.floor(p.lat / cellSize)}_${Math.floor(p.lon / cellSize)}`;
          if (!buckets.has(key)) buckets.set(key, []);
          buckets.get(key).push(p);
        });
        buckets.forEach((group) => {
          if (group.length === 1) return drawStop(group[0]);
          const count = group.length;
          const avgLat = group.reduce((s, x) => s + x.lat, 0) / count;
          const avgLon = group.reduce((s, x) => s + x.lon, 0) / count;
          const icon = window.L.divIcon({
            className: "",
            iconSize: [34, 34],
            iconAnchor: [17, 17],
            html: `<div style="width:34px;height:34px;border-radius:10px;background:#5B21B6;color:#FFF;border:2px solid #DDD6FE;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:11px;cursor:pointer;">${count}</div>`,
          });
          const m = window.L.marker([avgLat, avgLon], { icon });
          m.on("click", () => leafletMapRef.current?.setView([avgLat, avgLon], Math.min(15, mapZoom + 2), { animate: false }));
          m.addTo(markerLayerRef.current);
        });
      } else {
        filtered.forEach(drawStop);
      }
    }
  }, [activeTab, heatmapPoints, heatmapFilter, clusterMode, mapZoom]);

  useEffect(() => {
    const abortCtrl = new AbortController();
    if (activeTab !== "passenger" || !selectedBus) {
      if (passengerLeafletMapRef.current) {
        passengerLeafletMapRef.current.remove();
        passengerLeafletMapRef.current = null;
        passengerLayerRef.current = null;
        liveBusLayerRef.current = null;
        passengerMarkersBySeqRef.current = {};
      }
      return;
    }
    if (!window.L || !passengerMapContainerRef.current) return;
    if (!passengerLeafletMapRef.current) {
      const map = window.L.map(passengerMapContainerRef.current, { preferCanvas: true, zoomAnimation: false, fadeAnimation: false }).setView([17.4126, 78.4772], 12);
      window.L.tileLayer(MAP_TILE_URL, { attribution: MAP_TILE_ATTRIBUTION, maxZoom: 19, keepBuffer: 1, updateWhenIdle: true }).addTo(map);
      passengerLeafletMapRef.current = map;
      passengerLayerRef.current = window.L.layerGroup().addTo(map);
      liveBusLayerRef.current = window.L.layerGroup().addTo(map);
    }
    if (passengerLayerRef.current && routeForecast?.stops) {
      passengerLayerRef.current.clearLayers();
      passengerMarkersBySeqRef.current = {};
      const validStops = routeForecast.stops
        .map((st) => ({ ...st, latNum: Number(st.lat ?? st.stop_lat), lonNum: Number(st.lon ?? st.stop_lon) }))
        .filter((st) => !Number.isNaN(st.latNum) && !Number.isNaN(st.lonNum));
      if (validStops.length > 0) {
        const latLngs = validStops.map((st) => [st.latNum, st.lonNum]);
        const line = window.L.polyline(smoothCurveCoords(latLngs), { color: "#5B21B6", weight: 5, opacity: 0.9 }).addTo(passengerLayerRef.current);
        getRoadSnappedCoords(latLngs, abortCtrl.signal).then((snapped) => {
          if (!abortCtrl.signal.aborted && line && snapped.length >= 2) line.setLatLngs(snapped);
        });
        validStops.forEach((st) => {
          const occ = formatOccupancy(st.predicted_passengers, st.bus_capacity || selectedBus.bus_capacity, st.occupancy_pct);
          const tier = normalizeTier(st.crowd_level, occ.pct);
          const style = CROWD_STYLES[tier] || CROWD_STYLES.Moderate;
          const marker = window.L.circleMarker([st.latNum, st.lonNum], { radius: 6, fillColor: style.hex, color: "#4C1D95", weight: 2, fillOpacity: 0.95 });
          marker.bindPopup(`<b>#${st.stop_sequence} ${st.stop_name}</b><br/>${tier} · ${occ.pct}%`);
          marker.on("click", () => setActiveStopSeq(st.stop_sequence));
          marker.addTo(passengerLayerRef.current);
          passengerMarkersBySeqRef.current[st.stop_sequence] = marker;
        });
        passengerLeafletMapRef.current.invalidateSize();
        passengerLeafletMapRef.current.fitBounds(latLngs, { padding: [36, 36], animate: false });
      }
    }
    return () => abortCtrl.abort();
  }, [activeTab, selectedBus?.route_id, routeForecast]);

  useEffect(() => {
    if (!liveBusLayerRef.current || !window.L || !selectedBus) return;
    liveBusLayerRef.current.clearLayers();
    liveVehicles.forEach((v) => {
      const icon = window.L.divIcon({
        className: "",
        iconSize: [84, 28],
        iconAnchor: [42, 14],
        html: `<div style="display:inline-flex;align-items:center;gap:4px;background:#5B21B6;color:#FFF;border:2px solid #DDD6FE;border-radius:10px;padding:3px 9px;font-size:11px;font-weight:700;">Bus ${selectedBus.route_number}</div>`,
      });
      window.L.marker([v.lat, v.lon], { icon, zIndexOffset: 1000 }).addTo(liveBusLayerRef.current);
    });
  }, [liveVehicles, selectedBus?.route_id]);

  const focusStopOnMap = (st) => {
    setActiveStopSeq(st.stop_sequence);
    const latNum = Number(st.lat ?? st.stop_lat);
    const lonNum = Number(st.lon ?? st.stop_lon);
    if (passengerLeafletMapRef.current && !Number.isNaN(latNum) && !Number.isNaN(lonNum)) {
      passengerLeafletMapRef.current.setView([latNum, lonNum], 15, { animate: false });
      passengerMarkersBySeqRef.current[st.stop_sequence]?.openPopup();
    }
  };

  const displayedStops = stopFilter === "QUIET" ? stops.filter((s) => (s.route_count || 0) <= 15) : stops;
  const activeStopBuses = buses.filter((b) => (b.eta_mins ?? 0) <= 120);
  const laterStopBuses = buses.filter((b) => (b.eta_mins ?? 0) > 120);

  const rawJourneyOptions = (journeyResponse?.options || []).filter((opt) => (opt.total_duration_mins ?? 0) <= 180);
  const availableBays = Array.from(new Set(rawJourneyOptions.map(getPrimaryBoardStop)));

  const sortedJourneyOptions = [...rawJourneyOptions]
    .filter((opt) => selectedBayFilter === "ALL" || getPrimaryBoardStop(opt) === selectedBayFilter)
    .sort((a, b) => {
      if (sortBy === "fastest") return a.total_duration_mins - b.total_duration_mins;
      if (sortBy === "lowest_crowd") return getOptionOccupancy(a).pct - getOptionOccupancy(b).pct || a.total_duration_mins - b.total_duration_mins;
      if (sortBy === "earliest") return a.first_bus_eta_mins - b.first_bus_eta_mins;
      if (sortBy === "fewest_interchanges") return a.interchanges_count - b.interchanges_count || a.total_duration_mins - b.total_duration_mins;
      return 0;
    })
    .slice(0, 20);

  const selectTab = (tab) => {
    setActiveTab(tab);
    setOpenMenu(null);
    if (tab === "passenger") closeBusRouteMap();
    if (tab === "journey" && !journeyResponse) handlePlanJourneySubmit(srcQuery, dstQuery);
  };

  const heroOption = sortedJourneyOptions.find((opt) => opt.journey_id === activeJourney?.journey_id) || sortedJourneyOptions[0] || null;
  const handleBayFilter = (bay) => {
    setSelectedBayFilter(bay);
    if (heroOption && bay !== "ALL" && getPrimaryBoardStop(heroOption) !== bay) {
      setActiveJourney(null);
      if (journeyModeActive) stopGpsSharing();
      setJourneyModeActive(false);
      setActiveLegIdx(0);
      setJourneyAlert("");
    }
  };
  const heroOcc = heroOption ? getOptionOccupancy(heroOption) : null;
  const dataSourceLabel = metrics?.data_source || "synthetic";

  return (
    <div className="min-h-screen bg-[#F3F2F8] text-slate-900 font-body antialiased pb-20 lg:pb-6">
      <header className="sticky top-0 z-30 bg-[#5B21B6] text-white shadow-md">
        <div className="max-w-[1440px] mx-auto px-4 lg:px-6 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-white/15 flex items-center justify-center">
              <Navigation size={18} />
            </div>
            <div className="leading-tight">
              <div className="font-bold text-sm tracking-tight">Crowd Sense</div>
              <div className="text-[11px] text-purple-200">Hyderabad · TGSRTC · {dataSourceLabel}</div>
            </div>
          </div>

          <nav aria-label="Primary tabs" className="hidden lg:flex items-center gap-1 bg-white/10 p-1 rounded-xl">
            {[
              ["journey", "Planner"],
              ["passenger", "Stops & Live"],
              ["operator", "Analytics"],
            ].map(([tab, label]) => (
              <button
                key={tab}
                type="button"
                onClick={() => selectTab(tab)}
                className={`px-4 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                  activeTab === tab ? "bg-white text-[#5B21B6]" : "text-purple-100 hover:bg-white/10"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div ref={headerPickerRef} className="flex items-center gap-2">
            <div className="relative flex items-center gap-1 px-2 py-1 rounded-xl bg-white/15 text-xs font-mono text-white">
              <button
                type="button"
                aria-label="Day of week"
                onClick={() => setOpenMenu(openMenu === "day" ? null : "day")}
                className="px-2 py-1 rounded-lg hover:bg-white/15 transition-colors cursor-pointer"
              >
                {DAYS[dayOfWeek].slice(0, 3)} ▾
              </button>
              <span className="text-purple-200">·</span>
              <button
                type="button"
                aria-label="Forecast hour"
                onClick={() => setOpenMenu(openMenu === "hour" ? null : "hour")}
                className="px-2 py-1 rounded-lg hover:bg-white/15 transition-colors cursor-pointer"
              >
                {String(hour).padStart(2, "0")}:00 ▾
              </button>

              {openMenu === "day" && (
                <div className="absolute right-12 top-full mt-2 w-24 rounded-2xl bg-white text-slate-800 shadow-xl border border-purple-100 p-1.5 z-50">
                  {DAYS.map((d, idx) => (
                    <button
                      key={d}
                      type="button"
                      onClick={() => {
                        setDayOfWeek(idx);
                        setOpenMenu(null);
                      }}
                      className={`w-full text-left px-3 py-1.5 rounded-xl text-xs font-medium ${
                        dayOfWeek === idx ? "bg-[#5B21B6] text-white" : "hover:bg-purple-50 text-slate-700"
                      }`}
                    >
                      {d.slice(0, 3)}
                    </button>
                  ))}
                </div>
              )}

              {openMenu === "hour" && (
                <div className="absolute right-0 top-full mt-2 w-28 max-h-60 overflow-y-auto rounded-2xl bg-white text-slate-800 shadow-xl border border-purple-100 p-1.5 z-50">
                  {HOURS.map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => {
                        setHour(h);
                        setOpenMenu(null);
                      }}
                      className={`w-full text-left px-3 py-1.5 rounded-xl text-xs font-mono ${
                        hour === h ? "bg-[#5B21B6] text-white" : "hover:bg-purple-50 text-slate-700"
                      }`}
                    >
                      {String(h).padStart(2, "0")}:00
                    </button>
                  ))}
                </div>
              )}
            </div>
            <button type="button" aria-label="Sync GTFS-RT" onClick={handleSyncGtfsRt} disabled={syncingGtfsRt} className="w-9 h-9 rounded-xl bg-white/15 flex items-center justify-center hover:bg-white/25">
              <RefreshCw size={14} className={syncingGtfsRt ? "animate-spin" : ""} />
            </button>
          </div>
        </div>
      </header>

      {(errorBanner || feedbackToast) && (
        <div className="max-w-[1440px] mx-auto px-4 lg:px-6 pt-3 flex flex-col gap-2">
          {errorBanner && (
            <div className="rounded-2xl bg-red-50 border border-red-200 px-4 py-2.5 text-xs text-red-800 flex items-center justify-between gap-2">
              <span>{errorBanner}</span>
              <button type="button" onClick={() => (activeTab === "journey" ? handlePlanJourneySubmit() : handleSearch(query))} className="px-3 py-1 rounded-lg bg-red-700 text-white font-semibold">Retry</button>
            </div>
          )}
          {feedbackToast && (
            <div className="rounded-2xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 text-xs text-emerald-800 flex items-center gap-2">
              <ThumbsUp size={14} /> {feedbackToast}
            </div>
          )}
        </div>
      )}

      {activeTab === "journey" && (
        <main className="max-w-[1440px] mx-auto px-4 lg:px-6 pt-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 flex flex-col gap-4">
            <form
              onSubmit={(e) => { e.preventDefault(); handlePlanJourneySubmit(srcQuery, dstQuery); }}
              className="rounded-3xl bg-[#5B21B6] text-white p-5 shadow-lg flex flex-col gap-3"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wider text-purple-200 font-semibold">Plan Your Trip</span>
                <span className="text-[11px] font-mono bg-white/15 px-2.5 py-0.5 rounded-full">
                  {selectedSrcStop ? "Specific Bay" : "All Hub Bays"}
                </span>
              </div>

              <div className="grid grid-cols-[1fr_auto_1fr] gap-2 items-center">
                <div className="relative">
                  <input
                    type="text"
                    value={srcQuery}
                    onFocus={() => setShowSrcDropdown(true)}
                    onBlur={() => setTimeout(() => setShowSrcDropdown(false), 150)}
                    onChange={(e) => { setSrcQuery(e.target.value); setSelectedSrcStop(null); setShowSrcDropdown(true); }}
                    placeholder="From hub or stand"
                    className="w-full rounded-2xl bg-white text-slate-900 px-3.5 py-2.5 text-xs font-semibold focus:outline-none"
                  />
                  {showSrcDropdown && srcMatches.length > 0 && (
                    <div className="absolute left-0 right-0 top-full mt-1 z-30 max-h-48 overflow-y-auto rounded-2xl bg-white text-slate-900 shadow-xl border border-purple-100">
                      <button
                        type="button"
                        onMouseDown={() => {
                          setSelectedSrcStop(null);
                          setShowSrcDropdown(false);
                        }}
                        className="w-full text-left px-3 py-2 text-xs font-semibold text-[#5B21B6] bg-purple-50/70 hover:bg-purple-100 border-b border-purple-100"
                      >
                        Use all matching stands ({srcMatches.slice(0, 6).length})
                      </button>
                      {srcMatches.slice(0, 8).map((s) => (
                        <button key={s.stop_id} type="button" onMouseDown={() => { setSelectedSrcStop(s); setSrcQuery(s.stop_name); setShowSrcDropdown(false); }} className="w-full text-left px-3 py-2 text-xs hover:bg-purple-50 flex justify-between">
                          <span className="truncate">{s.stop_name}</span>
                          <span className="font-mono text-[10px] text-slate-400">{s.route_count}r</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  aria-label="Swap origin and destination"
                  onClick={() => {
                    const tmpQ = srcQuery; const tmpStop = selectedSrcStop;
                    setSrcQuery(dstQuery); setDstQuery(tmpQ); setSelectedSrcStop(selectedDstStop); setSelectedDstStop(tmpStop);
                    executeJourneyPlan(selectedDstStop?.stop_id || dstQuery.trim(), tmpStop?.stop_id || tmpQ.trim(), 0);
                  }}
                  className="w-9 h-9 rounded-full bg-white/15 hover:bg-white/25 flex items-center justify-center"
                >
                  <ArrowRight size={15} />
                </button>

                <div className="relative">
                  <input
                    type="text"
                    value={dstQuery}
                    onFocus={() => setShowDstDropdown(true)}
                    onBlur={() => setTimeout(() => setShowDstDropdown(false), 150)}
                    onChange={(e) => { setDstQuery(e.target.value); setSelectedDstStop(null); setShowDstDropdown(true); }}
                    placeholder="To stop"
                    className="w-full rounded-2xl bg-white text-slate-900 px-3.5 py-2.5 text-xs font-semibold focus:outline-none"
                  />
                  {showDstDropdown && dstMatches.length > 0 && (
                    <div className="absolute left-0 right-0 top-full mt-1 z-30 max-h-48 overflow-y-auto rounded-2xl bg-white text-slate-900 shadow-xl border border-purple-100">
                      {dstMatches.slice(0, 8).map((s) => (
                        <button key={s.stop_id} type="button" onMouseDown={() => { setSelectedDstStop(s); setDstQuery(s.stop_name); setShowDstDropdown(false); }} className="w-full text-left px-3 py-2 text-xs hover:bg-purple-50 flex justify-between">
                          <span className="truncate">{s.stop_name}</span>
                          <span className="font-mono text-[10px] text-slate-400">{s.route_count}r</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <select value={departureMode} onChange={(e) => { const m = e.target.value; setDepartureMode(m); if (journeyResponse && m !== "future") executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery.trim(), selectedDstStop?.stop_id || dstQuery.trim(), 0, priority, maxInterchanges, m); }} className="rounded-xl bg-white/15 px-2.5 py-2 text-xs text-white focus:outline-none">
                  <option value="sidebar" className="text-slate-900">{String(hour).padStart(2, "0")}:00</option>
                  <option value="now" className="text-slate-900">Now</option>
                  <option value="future" className="text-slate-900">Custom</option>
                </select>
                <select value={priority} onChange={(e) => { const v = e.target.value; setPriority(v); setSortBy("recommended"); if (journeyResponse) executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery.trim(), selectedDstStop?.stop_id || dstQuery.trim(), delayOffsetMins, v, maxInterchanges); }} className="rounded-xl bg-white/15 px-2.5 py-2 text-xs text-white focus:outline-none">
                  <option value="balanced" className="text-slate-900">Balanced</option>
                  <option value="fastest" className="text-slate-900">Fastest</option>
                  <option value="least_crowded" className="text-slate-900">Low Crowd</option>
                </select>
                <select value={maxInterchanges} onChange={(e) => { const v = Number(e.target.value); setMaxInterchanges(v); if (journeyResponse) executeJourneyPlan(selectedSrcStop?.stop_id || srcQuery.trim(), selectedDstStop?.stop_id || dstQuery.trim(), delayOffsetMins, priority, v); }} className="rounded-xl bg-white/15 px-2.5 py-2 text-xs text-white focus:outline-none">
                  <option value={2} className="text-slate-900">≤ 2 Xfers</option>
                  <option value={1} className="text-slate-900">≤ 1 Xfer</option>
                  <option value={0} className="text-slate-900">Direct</option>
                </select>
              </div>

              {departureMode === "future" && (
                <input type="time" value={futureTime} onChange={(e) => setFutureTime(e.target.value)} className="rounded-xl bg-white/15 px-3 py-2 text-xs font-mono text-white" />
              )}

              <button type="submit" disabled={loadingJourney} className="w-full rounded-2xl bg-white text-[#5B21B6] py-2.5 text-xs font-bold hover:bg-purple-50 disabled:opacity-60">
                {loadingJourney ? "Searching buses..." : "Search Bus Routes"}
              </button>
            </form>

            <div className="rounded-3xl bg-white border border-slate-200/80 p-4 shadow-sm flex flex-col gap-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-sm font-bold text-slate-900">{sortedJourneyOptions.length} Bus Options</h2>
                <select aria-label="Sort journeys" value={sortBy} onChange={(e) => setSortBy(e.target.value)} className="rounded-xl bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700">
                  <option value="recommended">Recommended</option>
                  <option value="fastest">Fastest</option>
                  <option value="lowest_crowd">Least Crowd</option>
                  <option value="earliest">Shortest Wait</option>
                </select>
              </div>

              {availableBays.length > 1 && (
                <div className="flex flex-wrap gap-1.5">
                  <button type="button" onClick={() => handleBayFilter("ALL")} className={`px-2.5 py-1 rounded-full text-[11px] font-semibold ${selectedBayFilter === "ALL" ? "bg-[#5B21B6] text-white" : "bg-[#F3F2F8] text-slate-700"}`}>
                    All Stands ({rawJourneyOptions.length})
                  </button>
                  {availableBays.map((bay) => (
                    <button key={bay} type="button" onClick={() => handleBayFilter(bay)} className={`px-2.5 py-1 rounded-full text-[11px] font-semibold ${selectedBayFilter === bay ? "bg-[#5B21B6] text-white" : "bg-[#F3F2F8] text-slate-700"}`}>
                      {bay}
                    </button>
                  ))}
                </div>
              )}

              <div className="flex flex-col gap-2.5 max-h-[460px] overflow-y-auto pr-1">
                {loadingJourney ? (
                  <div className="py-8 text-center text-xs text-slate-500">Evaluating direct & connecting buses...</div>
                ) : sortedJourneyOptions.length === 0 ? (
                  <div className="py-8 text-center text-xs text-slate-500">No buses found for this corridor.</div>
                ) : (
                  sortedJourneyOptions.map((opt) => {
                    const occ = getOptionOccupancy(opt);
                    const style = CROWD_STYLES[occ.tier] || CROWD_STYLES.Moderate;
                    const isSelected = heroOption?.journey_id === opt.journey_id;
                    const boardStop = getPrimaryBoardStop(opt);
                    return (
                      <article
                        key={opt.journey_id}
                        onClick={() => { setActiveJourney(opt); setJourneyModeActive(false); setActiveLegIdx(0); }}
                        className={`rounded-2xl p-3.5 cursor-pointer border transition-all flex flex-col gap-2 ${
                          isSelected ? "border-[#5B21B6] bg-purple-50/60 shadow-sm" : "border-slate-200 bg-white hover:border-purple-300"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            {opt.legs.map((lg, idx) => (
                              <span key={lg.leg_number} className="px-2.5 py-0.5 rounded-lg bg-[#5B21B6] text-white font-mono text-xs font-semibold">
                                {idx > 0 ? "→ " : ""}{lg.route_number}
                              </span>
                            ))}
                          </div>
                          <span className="font-mono text-sm font-bold text-[#5B21B6]">{formatDuration(opt.total_duration_mins, true)}</span>
                        </div>

                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="text-slate-700 font-medium truncate">Board: {boardStop}</span>
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${style.badge}`}>{occ.tier}</span>
                        </div>

                        <div className="flex items-center gap-3 text-[11px] text-slate-500 font-mono">
                          <span className="inline-flex items-center gap-1"><Clock size={12} />{formatDuration(opt.first_bus_eta_mins, true)} wait</span>
                          <span className="inline-flex items-center gap-1"><Footprints size={12} />{opt.total_walking_m || 0}m walk</span>
                          <span className="ml-auto text-[10px]">{formatProvenance(opt, dataSourceLabel)}</span>
                        </div>

                        <div className="flex items-center gap-2">
                          <div className="flex-1 h-1.5 rounded-full bg-slate-100 overflow-hidden">
                            <div className={`h-full ${style.bar}`} style={{ width: `${occ.barWidth}%` }} />
                          </div>
                          <span className={`font-mono text-xs font-semibold ${style.text}`}>{occ.pct}%</span>
                        </div>

                        {(opt.footboard_risk || opt.high_crowd_warning) && (
                          <div className="text-[11px] text-red-700 flex items-center gap-1">
                            <ShieldAlert size={12} /> {opt.high_crowd_warning || "Footboard risk reported"}
                          </div>
                        )}
                      </article>
                    );
                  })
                )}
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 flex flex-col gap-4">
            <section className="rounded-3xl bg-white border border-slate-200/80 p-4 shadow-sm flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h1 className="text-base font-bold text-slate-900">
                    {heroOption ? `Route ${heroOption.legs.map((l) => l.route_number).join(" → ")}` : "Live Route Map"}
                  </h1>
                  <p className="text-xs text-slate-500">
                    {heroOption ? `Board at ${getPrimaryBoardStop(heroOption)} · ${heroOcc.tier} (${heroOcc.pct}%) · ${formatProvenance(heroOption, dataSourceLabel)}` : "Select a journey option"}
                  </p>
                </div>

                {heroOption && (
                  <div className="flex items-center gap-2">
                    {!journeyModeActive ? (
                      <button type="button" onClick={handleStartJourneyMode} className="px-4 py-2 rounded-xl bg-[#5B21B6] text-white text-xs font-semibold inline-flex items-center gap-1.5">
                        <Play size={13} /> Start Trip
                      </button>
                    ) : (
                      <>
                        <button type="button" onClick={handleSimulateDelayRecalculate} className="px-3 py-2 rounded-xl bg-amber-50 text-amber-800 border border-amber-200 text-xs font-semibold inline-flex items-center gap-1">
                          <RefreshCw size={12} /> +8m Delay
                        </button>
                        <button type="button" onClick={() => { setJourneyModeActive(false); stopGpsSharing(); setJourneyAlert(""); }} className="px-3 py-2 rounded-xl bg-red-600 text-white text-xs font-semibold inline-flex items-center gap-1">
                          <Square size={12} /> End
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>

              {journeyModeActive && journeyAlert && (
                <div className="rounded-2xl bg-purple-50 border border-purple-200 px-4 py-2.5 text-xs text-purple-900 flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-2"><Bell size={14} />{journeyAlert}</span>
                  {heroOption?.legs?.length > 1 && (
                    <button type="button" disabled={activeLegIdx >= heroOption.legs.length - 1} onClick={() => { const n = Math.min(heroOption.legs.length - 1, activeLegIdx + 1); setActiveLegIdx(n); setJourneyAlert(`Leg ${n + 1}: Board Bus ${heroOption.legs[n].route_number}.`); }} className="px-3 py-1 rounded-lg bg-[#5B21B6] text-white text-[11px] font-semibold disabled:opacity-40">
                      Next Leg
                    </button>
                  )}
                </div>
              )}

              <div className="h-[380px] rounded-2xl overflow-hidden border border-slate-200">
                {heroOption ? (
                  <JourneyMap journey={heroOption} sourceStopName={getPrimaryBoardStop(heroOption)} />
                ) : (
                  <div className="h-full bg-slate-100 flex items-center justify-center text-xs text-slate-500">No corridor selected.</div>
                )}
              </div>
            </section>

            {!loadingJourney && heroOption && journeyResponse?.insight_context_id && journeyResponse?.insight_questions?.length > 0 && (
              <SmartInsights
                key={JSON.stringify([journeyResponse.insight_context_id, heroOption.journey_id, selectedBayFilter])}
                apiBase={API_BASE}
                contextId={journeyResponse.insight_context_id}
                questions={journeyResponse.insight_questions}
                selectedJourneyId={heroOption.journey_id}
                boardStopName={selectedBayFilter === "ALL" ? null : selectedBayFilter}
                optionCount={sortedJourneyOptions.length}
              />
            )}

            {heroOption?.legs?.length > 0 && (
              <section className="rounded-3xl bg-white border border-slate-200/80 p-5 shadow-sm flex flex-col gap-3">
                <h2 className="text-sm font-bold text-slate-900">Your Trip Timeline</h2>
                <div className="flex flex-col gap-2.5">
                  {heroOption.legs.map((lg, idx) => (
                    <div key={lg.leg_number} className="rounded-2xl bg-[#5B21B6] text-white px-4 py-3 flex items-center justify-between gap-3">
                      <div className="min-w-0">
                        <div className="text-[11px] text-purple-200 font-mono">Leg {idx + 1} · Bus {lg.route_number}</div>
                        <div className="text-xs font-semibold truncate">{lg.board_stop_name || getPrimaryBoardStop(heroOption)} → {lg.drop_stop_name}</div>
                      </div>
                      <div className="text-right font-mono text-xs shrink-0">
                        <div>{formatDuration(lg.arrival_eta_mins, true)} wait</div>
                        <div className="text-purple-200">{lg.occupancy_pct ?? "—"}%</div>
                      </div>
                    </div>
                  ))}
                </div>
                <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 font-mono">
                  <span>Model: {metrics?.best_model || "XGBoost"}</span>
                  <span>MAE: {metrics?.models?.[metrics?.best_model]?.MAE ? `±${metrics.models[metrics.best_model].MAE}` : "—"}</span>
                  <span>Reports: {totalFeedbackReports}</span>
                </div>
              </section>
            )}
          </div>
        </main>
      )}

      {activeTab === "passenger" && !selectedBus && (
        <main className="max-w-[1440px] mx-auto px-4 lg:px-6 pt-4 flex flex-col gap-4">
          <section className="rounded-3xl bg-white border border-slate-200/80 p-5 shadow-sm flex flex-col gap-3">
            <form className="flex flex-col sm:flex-row gap-2.5" onSubmit={(e) => { e.preventDefault(); handleSearch(); }}>
              <div className="relative flex-1 flex items-center">
                <Search size={16} className="text-slate-400 absolute left-3.5" />
                <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find Hyderabad bus stops or stands..." className="w-full rounded-2xl bg-[#F3F2F8] pl-10 pr-4 py-2.5 text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#5B21B6]" />
              </div>
              <button type="submit" className="px-6 py-2.5 rounded-2xl bg-[#5B21B6] text-white text-xs font-bold">Search</button>
            </form>

            <div className="flex flex-wrap gap-1.5">
              {QUICK_HUBS.map((hub) => (
                <button key={hub} type="button" onClick={() => handleSearch(hub)} className={`px-3.5 py-1.5 rounded-full text-xs font-medium ${query.toLowerCase() === hub.toLowerCase() ? "bg-[#5B21B6] text-white" : "bg-[#F3F2F8] text-slate-700 hover:bg-purple-100"}`}>{hub}</button>
              ))}
            </div>

            {stops.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-2 border-t border-slate-100 max-h-28 overflow-y-auto">
                {displayedStops.map((s) => (
                  <button key={s.stop_id} type="button" onClick={() => loadBusesForStop(s)} className={`px-3 py-1 rounded-full text-xs inline-flex items-center gap-1 ${selectedStop?.stop_id === s.stop_id ? "bg-[#5B21B6] text-white font-semibold" : "bg-slate-100 text-slate-700"}`}>
                    <MapPin size={11} /> {s.stop_name} ({s.route_count})
                  </button>
                ))}
              </div>
            )}
          </section>

          {selectedStop && (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {activeStopBuses.map((b) => {
                const occ = formatOccupancy(b.predicted_passengers, b.bus_capacity, b.occupancy_pct);
                const tier = normalizeTier(b.crowd_level, occ.pct);
                const style = CROWD_STYLES[tier] || CROWD_STYLES.Moderate;
                return (
                  <article key={b.route_id} onClick={() => openBusRouteMap(b)} className="rounded-3xl bg-white border border-slate-200/80 hover:border-[#5B21B6] p-4 shadow-sm cursor-pointer flex flex-col gap-3">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-1.5">
                          <h3 className="font-bold text-sm text-slate-900">Bus {b.route_number}</h3>
                          {b.recommended && <CheckCircle2 size={14} className="text-emerald-600" />}
                        </div>
                        {b.route_name && b.route_name.trim() !== String(b.route_number).trim() && (
                          <p className="text-xs text-slate-500 line-clamp-1">{b.route_name}</p>
                        )}
                        <p className="text-[10px] text-slate-400">{b.board_stop || selectedStop.stop_name} · {formatProvenance(b, dataSourceLabel)}</p>
                      </div>
                      <div className="text-right">
                        <div className="font-mono text-xs font-bold text-[#5B21B6]">{b.arrival_clock || formatDuration(b.eta_mins, true)}</div>
                        <span className={`inline-block mt-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold ${style.badge}`}>{tier}</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 rounded-full bg-slate-100 overflow-hidden">
                        <div className={`h-full ${style.bar}`} style={{ width: `${occ.barWidth}%` }} />
                      </div>
                      <span className={`font-mono text-xs font-semibold ${style.text}`}>{occ.pct}%</span>
                    </div>

                    <div className="flex flex-wrap gap-1 pt-2 border-t border-slate-100">
                      {FEEDBACK_OPTIONS.map((opt) => (
                        <button key={opt.value} type="button" onClick={(e) => handleReportCrowd(e, b.route_id, selectedStop.stop_id, opt.value)} className="px-2 py-0.5 rounded-lg bg-[#F3F2F8] hover:bg-purple-100 text-[10px] font-medium text-slate-700">
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </article>
                );
              })}
            </div>
          )}

          {laterStopBuses.length > 0 && (
            <div className="rounded-2xl bg-white border border-slate-200 p-3.5 flex flex-wrap gap-2 items-center">
              <span className="text-xs text-slate-500">Later (2h+):</span>
              {laterStopBuses.map((b) => (
                <span key={b.route_id} className="px-2.5 py-1 rounded-full bg-[#F3F2F8] text-xs font-mono text-slate-700">{b.route_number} · {b.arrival_clock || "Later"}</span>
              ))}
            </div>
          )}
        </main>
      )}

      {activeTab === "passenger" && selectedBus && (
        <main className="max-w-[1440px] mx-auto px-4 lg:px-6 pt-4 flex flex-col gap-4">
          <div className="rounded-3xl bg-white border border-slate-200/80 p-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button type="button" onClick={closeBusRouteMap} className="px-3.5 py-2 rounded-xl bg-[#F3F2F8] text-xs font-semibold text-slate-800 inline-flex items-center gap-1.5">
                <ArrowLeft size={14} /> Back
              </button>
              <div>
                <h1 className="font-bold text-sm text-slate-900">Bus {selectedBus.route_number}</h1>
                <p className="text-xs text-slate-500">{selectedBus.board_stop} · {formatProvenance(selectedBus, dataSourceLabel)}</p>
              </div>
            </div>
            <button type="button" onClick={() => toggleShareLiveGps(selectedBus.route_id, selectedBus.route_number)} className={`px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 ${sharingGps ? "bg-red-600 text-white" : "bg-[#5B21B6] text-white"}`}>
              <LocateFixed size={14} /> {sharingGps ? "Stop GPS" : "Share GPS"}
            </button>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-8 rounded-3xl bg-white border border-slate-200/80 p-3 shadow-sm">
              <div ref={passengerMapContainerRef} style={{ width: "100%", height: "460px" }} className="rounded-2xl overflow-hidden border border-slate-200" />
            </div>
            <div className="lg:col-span-4 rounded-3xl bg-white border border-slate-200/80 p-4 shadow-sm flex flex-col gap-2">
              <div className="text-sm font-bold text-slate-900 pb-2 border-b border-slate-100">
                {loadingRouteView ? "Loading stops..." : `Stops (${routeForecast?.stops?.length || 0})`}
              </div>
              <div className="flex flex-col gap-1.5 max-h-[410px] overflow-y-auto">
                {(routeForecast?.stops || []).map((st) => {
                  const occ = formatOccupancy(st.predicted_passengers, st.bus_capacity || selectedBus.bus_capacity, st.occupancy_pct);
                  const tier = normalizeTier(st.crowd_level, occ.pct);
                  const style = CROWD_STYLES[tier] || CROWD_STYLES.Moderate;
                  return (
                    <button key={`${st.stop_sequence}-${st.stop_id}`} type="button" onClick={() => focusStopOnMap(st)} className={`w-full text-left rounded-2xl p-3 border flex items-center justify-between gap-2 ${activeStopSeq === st.stop_sequence ? "border-[#5B21B6] bg-purple-50" : "border-slate-100 bg-[#F8F7FC]"}`}>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 truncate">#{st.stop_sequence} {st.stop_name}</div>
                        <div className="font-mono text-[10px] text-slate-500">{occ.pax}/{occ.cap} · {occ.pct}%</div>
                      </div>
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${style.badge}`}>{tier}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </main>
      )}

      {activeTab === "operator" && (
        <main className="max-w-[1440px] mx-auto px-4 lg:px-6 pt-4 flex flex-col gap-4">
          {metrics && (
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
              <div className="rounded-2xl bg-white border border-slate-200 p-4"><div className="text-[11px] text-slate-500">Model ({dataSourceLabel})</div><div className="font-bold text-sm text-[#5B21B6] mt-1">{metrics.best_model}</div></div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4"><div className="text-[11px] text-slate-500">Macro F1</div><div className="font-mono text-sm text-emerald-700 mt-1">{metrics.models?.[metrics.best_model]?.Macro_F1 ?? "—"}</div></div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4"><div className="text-[11px] text-slate-500">MAE</div><div className="font-mono text-sm text-slate-900 mt-1">±{metrics.models?.[metrics.best_model]?.MAE ?? "—"}</div></div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4"><div className="text-[11px] text-slate-500">Overcap Recall</div><div className="font-mono text-sm text-amber-700 mt-1">{metrics.models?.[metrics.best_model]?.Overcapacity_Detection_Recall ?? "—"}</div></div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4"><div className="text-[11px] text-slate-500">Reports</div><div className="font-mono text-sm text-[#5B21B6] mt-1">{totalFeedbackReports}</div></div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <section className="lg:col-span-7 rounded-3xl bg-white border border-slate-200 p-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-bold text-slate-900 inline-flex items-center gap-1.5"><MapIcon size={15} className="text-[#5B21B6]" /> Crowd Heatmap</h2>
                <div className="flex gap-1.5">
                  <button type="button" onClick={() => setClusterMode(!clusterMode)} className="px-3 py-1 rounded-xl bg-[#F3F2F8] text-xs font-medium text-slate-800">{clusterMode ? "Clustered" : "All Pins"}</button>
                  <button type="button" onClick={() => setHeatmapFilter(heatmapFilter === "OVER" ? "ALL" : "OVER")} className="px-3 py-1 rounded-xl bg-[#F3F2F8] text-xs font-medium text-slate-800">{heatmapFilter === "OVER" ? "≥100% Only" : "Filter ≥100%"}</button>
                </div>
              </div>
              <div ref={mapContainerRef} style={{ width: "100%", height: "350px" }} className="rounded-2xl overflow-hidden border border-slate-200" />
            </section>

            <section className="lg:col-span-5 rounded-3xl bg-white border border-slate-200 p-4 flex flex-col">
              <h2 className="text-sm font-bold text-slate-900 mb-3 inline-flex items-center gap-1.5"><Activity size={15} className="text-[#5B21B6]" /> Hourly Demand ({DAYS[dayOfWeek]})</h2>
              <div className="flex-1 min-h-[310px]">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={hourlyDemand}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="hour" stroke="#64748B" fontSize={11} />
                    <YAxis stroke="#64748B" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: "#FFFFFF", border: "1px solid #E2E8F0", borderRadius: "12px", color: "#0F172A" }} />
                    <Area type="monotone" dataKey="avg_passengers" stroke="#5B21B6" fill="#5B21B6" fillOpacity={0.18} strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="rounded-3xl bg-white border border-slate-200 p-4 overflow-x-auto">
            <h2 className="text-sm font-bold text-slate-900 mb-3 inline-flex items-center gap-1.5"><AlertTriangle size={15} className="text-amber-600" /> Busiest Stops</h2>
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[10px] uppercase text-slate-500">
                  <th className="py-2 px-3">Rank</th>
                  <th className="py-2 px-3">Stop</th>
                  <th className="py-2 px-3">Routes</th>
                  <th className="py-2 px-3">Occupancy</th>
                  <th className="py-2 px-3">Status</th>
                </tr>
              </thead>
              <tbody>
                {busiestStops.map((s, idx) => {
                  const occ = formatOccupancy(s.predicted_passengers, s.bus_capacity || s.intended_capacity, s.occupancy_pct);
                  const tier = normalizeTier(s.crowd_level, occ.pct);
                  const style = CROWD_STYLES[tier] || CROWD_STYLES.Moderate;
                  return (
                    <tr key={s.stop_id} className="border-b border-slate-100 hover:bg-purple-50/40">
                      <td className="py-2 px-3 font-mono text-slate-500">#{idx + 1}</td>
                      <td className="py-2 px-3 font-semibold text-slate-900">{s.stop_name}</td>
                      <td className="py-2 px-3 font-mono text-slate-500">{s.route_count}</td>
                      <td className="py-2 px-3 font-mono text-slate-800">{occ.pax}/{occ.cap} ({occ.pct}%)</td>
                      <td className="py-2 px-3"><span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${style.badge}`}>{tier}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>
        </main>
      )}

      <nav aria-label="Mobile navigation" className="lg:hidden fixed bottom-0 inset-x-0 z-40 bg-white border-t border-slate-200 p-1.5 grid grid-cols-3 gap-1">
        {[
          ["journey", "Planner", Navigation],
          ["passenger", "Stops", Search],
          ["operator", "Analytics", Radio],
        ].map(([tab, label, Icon]) => (
          <button key={tab} type="button" onClick={() => selectTab(tab)} className={`flex flex-col items-center gap-0.5 py-1.5 rounded-xl text-[11px] font-semibold ${activeTab === tab ? "bg-[#5B21B6] text-white" : "text-slate-600"}`}>
            <Icon size={15} /> {label}
          </button>
        ))}
      </nav>
    </div>
  );
}