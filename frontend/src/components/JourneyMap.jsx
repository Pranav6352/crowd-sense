import { useEffect, useRef } from "react";

const TILE_URL = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png";
const TILE_ATTRIBUTION = "&copy; OpenStreetMap contributors &copy; CARTO";
const HYDERABAD_CENTER = [17.4126, 78.4772];

function toLatLng(point) {
  if (!point) return null;
  const lat = Number(point.lat ?? point.stop_lat);
  const lon = Number(point.lon ?? point.stop_lon);
  if (Number.isNaN(lat) || Number.isNaN(lon)) return null;
  return [lat, lon];
}

function extractLegCoords(leg) {
  if (Array.isArray(leg?.polyline) && leg.polyline.length > 0) {
    return leg.polyline
      .map((p) => (Array.isArray(p) ? [Number(p[0]), Number(p[1])] : toLatLng(p)))
      .filter((c) => c && !Number.isNaN(c[0]) && !Number.isNaN(c[1]));
  }
  if (Array.isArray(leg?.stops) && leg.stops.length > 0) {
    return leg.stops.map(toLatLng).filter(Boolean);
  }
  const board = toLatLng({ lat: leg?.board_lat, lon: leg?.board_lon });
  const drop = toLatLng({ lat: leg?.drop_lat, lon: leg?.drop_lon });
  return [board, drop].filter(Boolean);
}

export default function JourneyMap({
  journey,
  sourceStopName = "Origin",
  activeLegIdx = 0,
  livePosition = null,
}) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerGroupRef = useRef(null);
  const trackingLayerRef = useRef(null);

  // 1. Initialize Leaflet map once and clean up on unmount
  useEffect(() => {
    const L = window.L;
    const container = containerRef.current;
    if (!L || !container || mapRef.current) return;

    const map = L.map(container, {
      preferCanvas: true,
      zoomAnimation: false,
      fadeAnimation: false,
    }).setView(HYDERABAD_CENTER, 12);

    L.tileLayer(TILE_URL, {
      attribution: TILE_ATTRIBUTION,
      subdomains: "abcd",
      maxZoom: 19,
      keepBuffer: 1,
      updateWhenIdle: true,
    }).addTo(map);

    const routeLayer = L.layerGroup().addTo(map);
    const trackingLayer = L.layerGroup().addTo(map);

    mapRef.current = map;
    layerGroupRef.current = routeLayer;
    trackingLayerRef.current = trackingLayer;

    return () => {
      routeLayer.clearLayers();
      trackingLayer.clearLayers();
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
      trackingLayerRef.current = null;
    };
  }, []);

  // 2. Render journey legs, stops, and transfer markers
  useEffect(() => {
    const L = window.L;
    const map = mapRef.current;
    const layerGroup = layerGroupRef.current;
    if (!L || !map || !layerGroup) return;

    layerGroup.clearLayers();
    const legs = Array.isArray(journey?.legs) ? journey.legs : [];
    const allBounds = [];

    legs.forEach((leg, idx) => {
      const coords = extractLegCoords(leg);
      const isActive = idx === activeLegIdx;
      const color = isActive ? "#5B21B6" : "#7C3AED";

      if (coords.length >= 2) {
        L.polyline(coords, {
          color,
          weight: isActive ? 5 : 3.5,
          opacity: isActive ? 0.95 : 0.65,
          dashArray: isActive ? null : "6 6",
        }).addTo(layerGroup);
        allBounds.push(...coords);
      }

      const boardPt = coords[0];
      const dropPt = coords[coords.length - 1];

      if (boardPt) {
        const label = idx === 0 ? `${sourceStopName} (Board)` : `Transfer ${idx}: ${leg.board_stop_name || "Stand"}`;
        L.circleMarker(boardPt, {
          radius: idx === 0 ? 8 : 7,
          fillColor: idx === 0 ? "#5B21B6" : "#F59E0B",
          color: "#FFFFFF",
          weight: 2,
          fillOpacity: 1,
        })
          .bindPopup(`<b>${label}</b><br/>Bus ${leg.route_number || ""}`)
          .addTo(layerGroup);
        allBounds.push(boardPt);
      }

      if (dropPt) {
        const isFinal = idx === legs.length - 1;
        L.circleMarker(dropPt, {
          radius: isFinal ? 8 : 6,
          fillColor: isFinal ? "#10B981" : "#FFFFFF",
          color: isFinal ? "#065F46" : "#5B21B6",
          weight: 2.5,
          fillOpacity: 1,
        })
          .bindPopup(`<b>${leg.drop_stop_name || "Stop"}</b>`)
          .addTo(layerGroup);
        allBounds.push(dropPt);
      }
    });

    map.invalidateSize();
    if (allBounds.length >= 2) {
      map.fitBounds(allBounds, { padding: [36, 36], animate: false });
    } else if (allBounds.length === 1) {
      map.setView(allBounds[0], 14, { animate: false });
    }
  }, [journey, sourceStopName, activeLegIdx]);

  // 3. Render live tracking marker without recreating the map
  useEffect(() => {
    const L = window.L;
    const map = mapRef.current;
    const trackingLayer = trackingLayerRef.current;
    if (!L || !map || !trackingLayer) return;

    trackingLayer.clearLayers();
    const pt = toLatLng(livePosition);
    if (!pt) return;

    const icon = L.divIcon({
      className: "",
      iconSize: [28, 28],
      iconAnchor: [14, 14],
      html: `<div style="width:28px;height:28px;border-radius:9999px;background:#5B21B6;border:3px solid #EDE9FE;box-shadow:0 2px 8px rgba(91,33,182,0.45);"></div>`,
    });

    L.marker(pt, { icon, zIndexOffset: 1000 }).addTo(trackingLayer);
  }, [livePosition]);

  return (
    <div
      ref={containerRef}
      style={{ width: "100%", height: "100%" }}
      aria-label="Journey route map"
    />
  );
}