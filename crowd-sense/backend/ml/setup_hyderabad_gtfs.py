import io
import sqlite3
import zipfile
from pathlib import Path
import pandas as pd
import requests

# Paths
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GTFS_DIR = DATA_DIR / "gtfs_raw"
DB_PATH = DATA_DIR / "hyderabad_transit.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
GTFS_DIR.mkdir(parents=True, exist_ok=True)

# Official TGSRTC Hyderabad City Bus GTFS mirror (Open Data Telangana)
GTFS_URL = "https://maps.reclaim.city/gtfs/hyderabad.zip"


def download_and_extract_gtfs():
    print(f"Downloading Hyderabad TGSRTC GTFS data from {GTFS_URL}...")
    response = requests.get(GTFS_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(GTFS_DIR)
    print(f"Extracted GTFS files to {GTFS_DIR}")


def build_sqlite_database():
    print("Loading GTFS tables...")
    routes = pd.read_csv(GTFS_DIR / "routes.txt", dtype=str)
    stops = pd.read_csv(GTFS_DIR / "stops.txt", dtype={"stop_id": str})
    trips = pd.read_csv(GTFS_DIR / "trips.txt", dtype=str)
    stop_times = pd.read_csv(
        GTFS_DIR / "stop_times.txt",
        usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"],
        dtype={"trip_id": str, "stop_id": str},
    )

    # Calculate Hub Score for every stop (how many unique routes serve this stop)
    print("Calculating stop hub scores across Hyderabad...")
    trip_route_map = trips[["trip_id", "route_id"]].drop_duplicates()
    stop_routes = stop_times[["trip_id", "stop_id"]].merge(trip_route_map, on="trip_id", how="inner")
    hub_scores = (
        stop_routes.groupby("stop_id")["route_id"]
        .nunique()
        .reset_index()
        .rename(columns={"route_id": "route_count"})
    )
    stops = stops.merge(hub_scores, on="stop_id", how="left")
    stops["route_count"] = stops["route_count"].fillna(1).astype(int)

    # Normalize hub score between 0.5 and 2.0 for ML demand modeling
    max_routes = max(stops["route_count"].max(), 1)
    stops["hub_score"] = (0.5 + 1.5 * (stops["route_count"] / max_routes)).round(3)

    # Save to SQLite with indexes for fast area/route search
    print(f"Building SQLite database at {DB_PATH}...")
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    routes.to_sql("routes", conn, index=False)
    stops.to_sql("stops", conn, index=False)
    trips.to_sql("trips", conn, index=False)
    stop_times.to_sql("stop_times", conn, index=False)

    # Create indexes so searching any area/stop in Hyderabad is instant
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX idx_stops_name ON stops(stop_name);")
    cursor.execute("CREATE INDEX idx_stops_id ON stops(stop_id);")
    cursor.execute("CREATE INDEX idx_trips_route ON trips(route_id);")
    cursor.execute("CREATE INDEX idx_stoptimes_trip ON stop_times(trip_id);")
    cursor.execute("CREATE INDEX idx_stoptimes_stop ON stop_times(stop_id);")
    conn.commit()
    conn.close()

    print("\n--- Hyderabad Transit Database Ready ---")
    print(f"Total Routes: {len(routes):,}")
    print(f"Total Stops:  {len(stops):,}")
    print(f"Total Trips:  {len(trips):,}")
    print("\nTop 10 Busiest Bus Hubs in Hyderabad (by route count):")
    top_hubs = stops.sort_values("route_count", ascending=False)[["stop_name", "route_count", "hub_score"]].head(10)
    print(top_hubs.to_string(index=False))


if __name__ == "__main__":
    download_and_extract_gtfs()
    build_sqlite_database()