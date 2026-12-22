"""Exercise the real FastAPI startup lifecycle with a temporary database."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main


class AppLifespanTests(unittest.TestCase):
    def test_startup_creates_database_indexes(self):
        expected = {
            "idx_stop_times_stop_id", "idx_stop_times_trip_id",
            "idx_trips_route_id", "idx_trips_trip_id", "idx_stops_stop_id",
        }
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "startup.db"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.executescript("""
                    CREATE TABLE stops (stop_id TEXT);
                    CREATE TABLE trips (trip_id TEXT, route_id TEXT);
                    CREATE TABLE stop_times (stop_id TEXT, trip_id TEXT);
                """)
            with patch.object(main, "DB_PATH", db):
                # Enter the context to trigger ASGI lifespan startup and shutdown.
                with TestClient(main.app) as client:
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    with closing(sqlite3.connect(db)) as conn:
                        indexes = {
                            row[0] for row in conn.execute(
                                "SELECT name FROM sqlite_master WHERE type='index'"
                            )
                        }
                    self.assertTrue(expected.issubset(indexes))


if __name__ == "__main__":
    unittest.main()
