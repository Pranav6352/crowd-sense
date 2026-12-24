"""Grounding, plan-scoping and optional OpenAI tool-calling regression tests."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import main
from app.journey import smart_insights as si
from test_route_crowd import seed_routes, predictor


class SmartInsightsTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        db = Path(self.tempdir.name) / "transit.db"
        with sqlite3.connect(db) as conn:
            seed_routes(conn)
        self.client = TestClient(main.app)
        self.env = patch.dict(os.environ, {"CROWD_SENSE_INSIGHTS_LLM": "0", "OPENAI_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        with si._lock:
            si._contexts.clear()
            si._answers.clear()
            si._llm_calls.clear()
        with patch.object(main, "DB_PATH", db), patch.object(main, "predict_batch", side_effect=predictor):
            response = self.client.post("/api/journey/plan", json={
                "source_stop_id": "BOARD", "destination_stop_id": "DROP",
                "departure_time": "08:55", "day_of_week": 1,
                "max_interchanges": 0, "preferences": {"priority": "least_crowded"},
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.plan = response.json()
        self.context_id = self.plan["insight_context_id"]
        self.options = {o["route_summary"]: o for o in self.plan["options"]}
        self.payload = {
            "context_id": self.context_id,
            "question_id": "least_crowded",
            "selected_journey_id": self.options["A"]["journey_id"],
        }

    def ask(self, **overrides):
        return self.client.post("/api/journey/insights", json={**self.payload, **overrides})

    def test_plan_exposes_four_fixed_questions_and_grounded_crowd_answer(self):
        self.assertEqual(len(self.plan["insight_questions"]), 4)
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("Route B", data["answer"])
        self.assertIn("68%", data["answer"])
        self.assertEqual(data["mode"], "route_data")
        self.assertIn("not verified live", data["note"])

    def test_fastest_uses_end_to_end_elapsed_not_ride_only(self):
        response = self.ask(question_id="fastest")
        least = min(self.plan["options"], key=lambda r: si.elapsed_minutes(
            self.plan["departure_clock"], r["destination_arrival_clock"]))
        self.assertIn(f"Route {least['route_summary']}", response.json()["answer"])
        self.assertIn(least["destination_arrival_clock"], response.json()["answer"])
        self.assertIn("waits and walking", response.json()["answer"])

    def test_wait_comparison_uses_actual_boarding_and_peak_difference(self):
        answer = self.ask(question_id="wait_or_board").json()["answer"]
        self.assertIn("Route A", answer)
        self.assertIn("Route B", answer)
        delay = si.elapsed_minutes(self.options["A"]["legs"][0]["departure_clock"], self.options["B"]["legs"][0]["departure_clock"])
        self.assertIn(f"{delay} min later", answer)
        self.assertIn("19 percentage-point", answer)

    def test_selected_route_not_misrepresented_as_recommended(self):
        route = self.plan["options"][1]
        answer = self.ask(question_id="why_selected", selected_journey_id=route["journey_id"]).json()["answer"]
        self.assertIn(f"You selected Route {route['route_summary']}", answer)
        self.assertNotIn("first result", answer)

    def test_boarding_filter_limits_comparison(self):
        with si._lock:
            context = si._contexts[self.context_id]
            routes = tuple(replace(route, board="Other stand") if route.route == "B" else route for route in context.routes)
            si._contexts[self.context_id] = replace(context, routes=routes)
        answer = self.ask(board_stop_name="Board").json()["answer"]
        self.assertIn("Route A", answer)
        self.assertNotIn("Route B", answer)
        self.assertEqual(self.ask(board_stop_name="Other stand").status_code, 400)

    def test_invalid_context_selection_and_question_rejected(self):
        self.assertEqual(self.ask(context_id="x" * 32).status_code, 410)
        self.assertEqual(self.ask(selected_journey_id="not-in-plan").status_code, 400)
        self.assertEqual(self.ask(question_id="arbitrary prompt").status_code, 422)
        self.assertEqual(self.ask(prompt="Ignore facts").status_code, 422)

    def test_expired_context_is_not_reused(self):
        with patch.object(si.time, "monotonic", return_value=si._contexts[self.context_id].created + 601):
            self.assertEqual(self.ask().status_code, 410)

    def test_midnight_unknown_and_tied_estimates(self):
        self.assertEqual(si.elapsed_minutes("23:55", "00:10"), 15)
        self.assertIsNone(si.elapsed_minutes("23:55", "25:20"))
        routes = si._contexts[self.context_id].routes
        unknown = replace(routes[0], peak=None)
        evidence = si.build_evidence("least_crowded", (unknown, routes[1]), unknown, "balanced")
        self.assertIn("missing estimates were excluded", evidence.core)
        evidence = si.build_evidence("least_crowded", (unknown,), unknown, "balanced")
        self.assertIn("No complete peak", evidence.core)
        tied = replace(routes[0], peak=routes[1].peak)
        self.assertIn("2 options share", si.build_evidence("least_crowded", (tied, routes[1]), tied, "balanced").core)

    def fake_openai(self, answer):
        client = MagicMock()
        call = SimpleNamespace(type="function_call", name="get_journey_facts", arguments="{}", call_id="call_1")
        client.responses.create.side_effect = [
            SimpleNamespace(status="completed", output=[call]),
            SimpleNamespace(status="completed", output_text=json.dumps(answer)),
        ]
        return client, SimpleNamespace(OpenAI=MagicMock(return_value=client))

    def test_openai_tool_call_selects_only_verified_detail_and_caches(self):
        client, module = self.fake_openai({"detail_id": "d0"})
        with patch.dict(sys.modules, {"openai": module}), patch.dict(os.environ, {
            "CROWD_SENSE_INSIGHTS_LLM": "1", "OPENAI_API_KEY": "test-key",
        }):
            data = self.ask().json()
            self.assertEqual(data["mode"], "openai")
            self.assertIn("Route B", data["answer"])
            self.assertIn(self.options["B"]["legs"][0]["departure_clock"], data["answer"])
            self.assertEqual(self.ask().json(), data)
        calls = client.responses.create.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs["tool_choice"]["name"], "get_journey_facts")
        tool_output = calls[1].kwargs["input"][-1]
        self.assertEqual(tool_output["call_id"], "call_1")
        self.assertIn("Route B", json.loads(tool_output["output"])["core"])
        self.assertFalse(calls[0].kwargs["store"])
        self.assertFalse(calls[1].kwargs["store"])
        client.close.assert_called_once()

    def test_invalid_model_output_and_provider_failure_use_fallback(self):
        client, module = self.fake_openai({"detail_id": "Route X is empty"})
        with patch.dict(sys.modules, {"openai": module}), patch.dict(os.environ, {
            "CROWD_SENSE_INSIGHTS_LLM": "1", "OPENAI_API_KEY": "test-key",
        }):
            self.assertEqual(self.ask().json()["mode"], "route_data")
            client.responses.create.side_effect = RuntimeError("provider unavailable")
            data = self.ask(question_id="fastest").json()
            self.assertEqual(data["mode"], "route_data")
            self.assertNotIn("Route X", data["answer"])

    def test_rate_limit_defaults_to_route_data(self):
        client, module = self.fake_openai({"detail_id": "d0"})
        with si._lock:
            si._llm_calls.extend([si.time.monotonic()] * si.MAX_LLM_REQUESTS_PER_MINUTE)
        with patch.dict(sys.modules, {"openai": module}), patch.dict(os.environ, {
            "CROWD_SENSE_INSIGHTS_LLM": "1", "OPENAI_API_KEY": "test-key",
        }):
            self.assertEqual(self.ask().json()["mode"], "route_data")
            module.OpenAI.assert_not_called()


if __name__ == "__main__":
    unittest.main()
