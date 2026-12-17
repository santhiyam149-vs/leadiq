import asyncio
import json
import unittest
from unittest.mock import patch

import pandas as pd

from app.main import app
from app.scoring import (
    MIN_RELIABLE_EFFECT,
    _background_mean_prob,
    _compute_shapley_effects,
    features,
    get_join_probability,
    score_enquiry,
    threshold,
    validate_enquiry,
)


def request_asgi(method, path, payload=None):
    """Execute an in-memory HTTP request against the FastAPI ASGI app."""

    async def _run():
        body_bytes = (
            json.dumps(payload).encode("utf-8")
            if payload is not None
            else b""
        )
        headers = []
        if payload is not None:
            headers.append((b"content-type", b"application/json"))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        sent_request = False
        response_done = asyncio.Event()

        async def receive():
            nonlocal sent_request
            if not sent_request and payload is not None:
                sent_request = True
                return {
                    "type": "http.request",
                    "body": body_bytes,
                    "more_body": False,
                }
            await response_done.wait()
            return {"type": "http.disconnect"}

        status_code = None
        response_headers = {}
        response_chunks = []

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers.update({
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                })
            elif message["type"] == "http.response.body":
                response_chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    response_done.set()

        await app(scope, receive, send)
        raw_body = b"".join(response_chunks).decode("utf-8")
        return status_code, response_headers, raw_body

    return asyncio.run(_run())


class TestAPIValidation(unittest.TestCase):
    def setUp(self):
        self.valid_payload = {
            "course": "Data Science",
            "source": "Referral",
            "location": "Mumbai",
            "response_time_minutes": 20,
            "follow_ups": 4,
        }

    def test_home_and_dashboard_routes(self):
        status, _, body = request_asgi("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "Running")

        dash_status, dash_headers, dash_body = request_asgi("GET", "/dashboard")
        self.assertEqual(dash_status, 200)
        self.assertIn("text/html", dash_headers.get("content-type", ""))
        self.assertIn("LeadIQ", dash_body)
        self.assertIn("/predict", dash_body)

    def test_valid_prediction_and_numeric_boundaries(self):
        for rt, fu in [(5, 0), (600, 8), (20, 4)]:
            payload = {
                **self.valid_payload,
                "response_time_minutes": rt,
                "follow_ups": fu,
            }
            status, _, body = request_asgi("POST", "/predict", payload)
            self.assertEqual(status, 200, f"Failed for rt={rt}, fu={fu}: {body}")
            data = json.loads(body)
            self.assertIn("lead_score", data)
            self.assertIn("reasons", data)
            self.assertEqual(len(data["reasons"]), 3)

    def test_missing_required_field_returns_422(self):
        payload = dict(self.valid_payload)
        del payload["course"]
        status, _, _ = request_asgi("POST", "/predict", payload)
        self.assertEqual(status, 422)

    def test_invalid_categories_and_empty_strings_return_400(self):
        bad_payloads = [
            {**self.valid_payload, "course": "Java"},
            {**self.valid_payload, "source": "YouTube"},
            {**self.valid_payload, "location": "Delhi"},
            {**self.valid_payload, "course": ""},
            {**self.valid_payload, "course": "   "},
        ]
        for payload in bad_payloads:
            status, _, body = request_asgi("POST", "/predict", payload)
            self.assertEqual(status, 400, f"Expected 400 for {payload}, got {status}")
            self.assertIsInstance(json.loads(body)["detail"], str)

    def test_out_of_range_numeric_inputs_return_422(self):
        bad_bounds = [
            {**self.valid_payload, "response_time_minutes": 0},
            {**self.valid_payload, "response_time_minutes": 4},
            {**self.valid_payload, "response_time_minutes": 601},
            {**self.valid_payload, "response_time_minutes": 999999},
            {**self.valid_payload, "follow_ups": -1},
            {**self.valid_payload, "follow_ups": 9},
            {**self.valid_payload, "follow_ups": 999},
            {**self.valid_payload, "response_time_minutes": 20.5},
        ]
        for payload in bad_bounds:
            status, _, body = request_asgi("POST", "/predict", payload)
            self.assertEqual(status, 422, f"Expected 422 for {payload}, got {status}: {body}")

    def test_boolean_inputs_rejected_with_422(self):
        for payload in [
            {**self.valid_payload, "response_time_minutes": True},
            {**self.valid_payload, "response_time_minutes": False},
            {**self.valid_payload, "follow_ups": True},
            {**self.valid_payload, "follow_ups": False},
        ]:
            status, _, body = request_asgi("POST", "/predict", payload)
            self.assertEqual(status, 422, f"Expected 422 for bool payload {payload}: {body}")

    def test_internal_error_logged_without_leaking_details(self):
        with patch("app.main.score_enquiry", side_effect=RuntimeError("secret db detail")), \
             patch("app.main.logger.exception") as mock_log:
            status, _, body = request_asgi("POST", "/predict", self.valid_payload)
        self.assertEqual(status, 500)
        detail = json.loads(body)["detail"]
        self.assertNotIn("secret db detail", detail)
        self.assertEqual(detail, "An internal error occurred while processing the enquiry.")
        mock_log.assert_called_once()


class TestScoringPriorityAndExplanations(unittest.TestCase):
    def test_direct_validation_bounds_and_types(self):
        base = {
            "course": "Data Science",
            "source": "Referral",
            "location": "Mumbai",
            "response_time_minutes": 20,
            "follow_ups": 4,
        }
        for bad in [
            {**base, "response_time_minutes": 4},
            {**base, "response_time_minutes": 601},
            {**base, "follow_ups": -1},
            {**base, "follow_ups": 9},
            {**base, "response_time_minutes": True},
            {**base, "follow_ups": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                validate_enquiry(bad)

    def test_score_probability_and_prediction_consistency(self):
        samples = [
            {"course": "Data Science", "source": "Referral", "location": "Mumbai", "response_time_minutes": 20, "follow_ups": 4},
            {"course": "Machine Learning", "source": "Walk-in", "location": "Pune", "response_time_minutes": 240, "follow_ups": 3},
            {"course": "Python", "source": "Instagram", "location": "Thane", "response_time_minutes": 180, "follow_ups": 1},
            {"course": "Web Development", "source": "Instagram", "location": "Pune", "response_time_minutes": 600, "follow_ups": 0},
        ]
        for enq in samples:
            result = score_enquiry(enq)
            raw_prob = get_join_probability(pd.DataFrame([{f: enq[f] for f in features}]))
            self.assertAlmostEqual(result["joining_probability"], round(raw_prob, 4), places=4)
            self.assertEqual(result["lead_score"], round(raw_prob * 100))
            self.assertGreaterEqual(result["lead_score"], 0)
            self.assertLessEqual(result["lead_score"], 100)
            expected_pred = "Joined" if raw_prob >= threshold else "Not Joined"
            self.assertEqual(result["prediction"], expected_pred)

    def test_priority_and_next_action_mapping_all_tiers(self):
        high_res = score_enquiry({
            "course": "Data Science", "source": "Referral", "location": "Mumbai",
            "response_time_minutes": 20, "follow_ups": 4
        })
        self.assertGreaterEqual(high_res["lead_score"], 70)
        self.assertEqual(high_res["priority"], "High")
        self.assertEqual(high_res["next_action"], "Call today")

        med_res = score_enquiry({
            "course": "Machine Learning", "source": "Walk-in", "location": "Pune",
            "response_time_minutes": 240, "follow_ups": 3
        })
        self.assertTrue(40 <= med_res["lead_score"] < 70)
        self.assertEqual(med_res["priority"], "Medium")
        self.assertEqual(med_res["next_action"], "Send fee details")

        low_res = score_enquiry({
            "course": "Python", "source": "Instagram", "location": "Thane",
            "response_time_minutes": 180, "follow_ups": 1
        })
        self.assertLess(low_res["lead_score"], 40)
        self.assertEqual(low_res["priority"], "Low")
        self.assertEqual(low_res["next_action"], "Follow up in 3 days")

    def test_shapley_explanations_structure_additivity_and_sanity(self):
        # 1. Exact Shapley efficiency axiom check
        enq = {
            "course": "Full Stack",
            "source": "Instagram",
            "location": "Mumbai",
            "response_time_minutes": 373,
            "follow_ups": 5,
        }
        prob, phi = _compute_shapley_effects(pd.DataFrame([{f: enq[f] for f in features}]))
        self.assertAlmostEqual(sum(phi.values()) + _background_mean_prob, prob, places=5)

        # 2. Case 11: 5 follow-ups must not be mislabeled as negative, and Instagram must be negative
        res_case11 = score_enquiry(enq)
        self.assertEqual(len(res_case11["reasons"]), 3)
        by_feat = {r["feature"]: r for r in res_case11["reasons"]}
        self.assertEqual(by_feat["source"]["type"], "negative")
        self.assertEqual(by_feat["follow_ups"]["type"], "positive")

        # 3. Modal Instagram enquiry should still surface Instagram as a negative driver
        modal_enq = {
            "course": "Data Science",
            "source": "Instagram",
            "location": "Mumbai",
            "response_time_minutes": 297,
            "follow_ups": 4,
        }
        res_modal = score_enquiry(modal_enq)
        self.assertEqual(len(res_modal["reasons"]), 3)
        self.assertTrue(
            any(r["feature"] == "source" and r["type"] == "negative" for r in res_modal["reasons"])
        )

        # 4. Every reason item conforms to schema and reliability threshold
        _, phi_modal = _compute_shapley_effects(pd.DataFrame([{f: modal_enq[f] for f in features}]))
        for reasons_list, phi_map in [(res_modal["reasons"], phi_modal), (res_case11["reasons"], phi)]:
            for r in reasons_list:
                self.assertIn(r["type"], ("positive", "negative", "unavailable"))
                self.assertTrue(isinstance(r["explanation"], str) and len(r["explanation"]) > 0)
                if r["type"] == "unavailable":
                    self.assertIsNone(r["feature"])
                    self.assertIn("0.5 percentage points", r["explanation"])
                else:
                    self.assertIn(r["feature"], features)
                    self.assertGreaterEqual(abs(phi_map[r["feature"]]), MIN_RELIABLE_EFFECT)


if __name__ == "__main__":
    unittest.main()
