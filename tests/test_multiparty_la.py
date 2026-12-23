"""Automated tests for live multi-party LA metrics (no preloaded demo data)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.session_manager import LearningSession

client = TestClient(app)


def test_live_multiparty_la_captures_non_adjacent_cross_addressee_expression() -> None:
    session = LearningSession(
        session_id="live-mp",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
    )
    session.process_message("student_b", "We need to measure solar energy here.", addressee_id="robot")
    session.process_message("robot", "How should we describe solar energy?", addressee_id="student_a")
    session.process_message("student_a", "Yes, solar energy powers the sensor.", addressee_id="robot")

    report = session.get_multiparty_la_report()
    expr = next(
        (se for se in report["shared_expressions"] if se["expression"] == "solar energy"),
        None,
    )
    assert expr is not None
    assert expr["initiated_by"] == "student_b"
    assert expr["established_by"] == "student_a"
    assert expr["in_pairwise_intersection"] is False

    ie_sum = report["robot_metrics"]["IE"] + report["students_metrics"]["IE"]
    ese_sum = report["robot_metrics"]["EsE"] + report["students_metrics"]["EsE"]
    assert abs(ie_sum - 1.0) < 0.02
    assert abs(ese_sum - 1.0) < 0.02
    assert 0.0 <= report["vocabulary_overlap"] <= 1.0


def test_multiparty_la_api_and_no_preloaded_demo_routes() -> None:
    # Paper/demo routes were removed cleanly.
    assert client.get("/api/paper-reference").status_code == 404
    assert client.post("/api/sessions/default/demo-table1").status_code == 404

    resp = client.get("/api/sessions/default/multiparty-la")
    assert resp.status_code == 200
    body = resp.json()
    assert "robot_metrics" in body
    assert "students_metrics" in body
    assert "comparison_vs_pairwise" in body
    assert "citation" not in body
