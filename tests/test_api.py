from __future__ import annotations

import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from julia_systemone_api.main import create_app


class FakeEngine:
    def __init__(self):
        self.calls = []

    def predict(self, *, state, questions):
        self.calls.append((state, questions))
        if state == "context overflow":
            raise ValueError("Game state exceeds lossless context budget")

        answers = {}
        for question_id, question in questions.items():
            kind = question["type"]
            if kind == "choice":
                keys = list(question["criteria"])
                answers[question_id] = {
                    "type": kind,
                    "choice": keys[-1],
                    "probabilities": {key: 1 / len(keys) for key in keys},
                    "max_probability": 1 / len(keys),
                }
            elif kind == "score":
                keys = [str(index) for index in range(len(question["criteria"]))]
                answers[question_id] = {
                    "type": kind,
                    "score": 1.25,
                    "probabilities": {key: 1 / len(keys) for key in keys},
                    "max_probability": 1 / len(keys),
                }
            else:
                answers[question_id] = {
                    "type": kind,
                    "noul": 0.8,
                    "probabilities": {"false": 0.2, "true": 0.8},
                }
        return {"answers": answers}


@pytest.fixture
def client():
    engine = FakeEngine()
    with TestClient(create_app(model_loader=lambda: engine)) as test_client:
        yield test_client, engine


def test_choice_with_two_candidates_preserves_caller_id_and_probabilities(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "The invoice has a duplicate payment.",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {"billing": "Payments", "shipping": "Delivery"},
                }
            },
        },
    )
    assert response.status_code == 200
    answer = response.json()["answers"]["route"]
    assert answer["choice"] == "shipping"
    assert answer["probabilities"] == {"billing": 0.5, "shipping": 0.5}
    assert answer["confidence"] == answer["max_probability"] == 0.5


def test_choice_accepts_multiple_candidates(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "A customer cannot log in.",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Choose a team.",
                    "criteria": {"billing": "Payment", "shipping": "Delivery", "access": "Login"},
                }
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["answers"]["route"]["choice"] == "access"


def test_score_keeps_ordered_expected_index_and_probabilities(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "The customer is annoyed but polite.",
            "questions": {
                "tone": {
                    "type": "score",
                    "instructions": "How frustrated is the customer?",
                    "criteria": ["calm", "annoyed", "angry"],
                }
            },
        },
    )
    assert response.status_code == 200
    answer = response.json()["answers"]["tone"]
    assert answer["score"] == 1.25
    assert answer["probabilities"] == {"0": pytest.approx(1 / 3), "1": pytest.approx(1 / 3), "2": pytest.approx(1 / 3)}
    assert answer["legend"] == {"0": "calm", "1": "annoyed", "2": "angry"}


def test_noul_passes_explicit_descriptions_in_boolean_order(client):
    test_client, engine = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "The incident blocks checkout.",
            "questions": {
                "urgent": {
                    "type": "noul",
                    "instructions": "Is the issue urgent?",
                    "criteria": {"true": "Checkout is blocked", "false": "No immediate impact"},
                }
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["answers"]["urgent"]["noul"] == 0.8
    assert response.json()["answers"]["urgent"]["probabilities"] == {"false": 0.2, "true": 0.8}
    assert engine.calls[0][1]["urgent"]["criteria"] == {
        "false": "No immediate impact",
        "true": "Checkout is blocked",
    }


def test_noul_without_criteria_uses_native_default(client):
    test_client, engine = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "The issue is resolved.",
            "questions": {"resolved": {"type": "noul", "instructions": "Is it resolved?"}},
        },
    )
    assert response.status_code == 200
    assert "criteria" not in engine.calls[0][1]["resolved"]


def test_multiple_questions_are_returned_in_one_response(client):
    test_client, engine = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": {"message": "Duplicate charge; customer is upset."},
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Choose a team.",
                    "criteria": {"billing": "Payments", "support": "Technical support"},
                },
                "frustration": {
                    "type": "score",
                    "instructions": "Rate frustration.",
                    "criteria": ["calm", "upset"],
                },
            },
        },
    )
    assert response.status_code == 200
    assert set(response.json()["answers"]) == {"team", "frustration"}
    assert isinstance(engine.calls[0][0], dict)


def test_empty_question_map_is_rejected(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={"model": "unknown", "state": "x", "questions": {}},
    )
    assert response.status_code == 422  # Empty question map is rejected before model routing.


def test_unknown_model_with_valid_questions_is_rejected(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "unknown",
            "state": "state",
            "questions": {"q": {"type": "noul", "instructions": "A?"}},
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize(
    "question",
    [
        {"type": "custom", "instructions": "Classify", "criteria": ["a", "b"]},
        {"type": "choice", "instructions": "Classify", "criteria": {"a": "A"}},
        {"type": "choice", "instructions": "Classify", "criteria": {str(i): str(i) for i in range(21)}},
        {"type": "score", "instructions": "Score", "criteria": ["only one"]},
    ],
)
def test_unsupported_type_and_invalid_option_counts_are_rejected(client, question):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={"model": "julia-1", "state": "state", "questions": {"q": question}},
    )
    assert response.status_code == 422


def test_empty_state_is_rejected(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={"model": "julia-1", "state": "  ", "questions": {"q": {"type": "noul", "instructions": "A?"}}},
    )
    assert response.status_code == 422


def test_context_overflow_is_returned_as_validation_error(client):
    test_client, _ = client
    response = test_client.post(
        "/v1/systemone",
        json={"model": "julia-1", "state": "context overflow", "questions": {"q": {"type": "noul", "instructions": "A?"}}},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_malformed_json_is_rejected(client):
    test_client, _ = client
    response = test_client.post("/v1/systemone", content="{", headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_not_ready_until_model_load_finishes():
    release_loader = Event()
    engine = FakeEngine()

    def slow_loader():
        release_loader.wait(timeout=5)
        return engine

    with TestClient(create_app(model_loader=slow_loader)) as test_client:
        assert test_client.get("/health/live").status_code == 200
        assert test_client.get("/health/ready").status_code == 503
        response = test_client.post(
            "/v1/systemone",
            json={"model": "julia-1", "state": "state", "questions": {"q": {"type": "noul", "instructions": "A?"}}},
        )
        assert response.status_code == 503
        release_loader.set()
        deadline = time.monotonic() + 2
        while test_client.get("/health/ready").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert test_client.get("/health/ready").status_code == 200


def test_metrics_count_only_inference_requests(client):
    from julia_systemone_api.metrics import REGISTRY

    test_client, _ = client
    labels = {"status": "200"}
    before = REGISTRY.get_sample_value("julia_systemone_requests_total", labels) or 0
    test_client.get("/health/ready")
    response = test_client.post(
        "/v1/systemone",
        json={
            "model": "julia-1",
            "state": "test",
            "questions": {
                "route": {"type": "choice", "instructions": "Choose", "criteria": {"a": "A", "b": "B"}}
            },
        },
    )
    assert response.status_code == 200
    result = test_client.get("/metrics")
    assert result.status_code == 200
    assert 'julia_systemone_requests_total{status="200"}' in result.text
    assert "julia_systemone_inference_duration_seconds_count" in result.text
    assert REGISTRY.get_sample_value("julia_systemone_requests_total", labels) == before + 1
    assert REGISTRY.get_sample_value("julia_systemone_requests_in_progress") == 0
