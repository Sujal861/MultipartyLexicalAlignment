"""API integration tests verifying backend authority and read-only glossary contract."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_glossary_endpoint_is_read_only_and_uses_single_source() -> None:
    resp = client.get("/api/glossary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["read_only"] is True
    assert body["source"] == "backend/app/nlp/fraction_glossary.py"
    assert any(e["concept_id"] == "proper_fraction" for e in body["entries"])

    # No vocabulary editing endpoints exist.
    assert client.post("/api/glossary", json={}).status_code == 405
    assert client.put("/api/glossary", json={}).status_code == 405
    assert client.delete("/api/glossary").status_code == 405


def test_api_enforces_single_pending_suggestion_and_alignment_rules() -> None:
    create = client.post(
        "/api/sessions",
        json={
            "participants": [
                {"participant_id": "student_a", "name": "Student A"},
                {"participant_id": "student_b", "name": "Student B"},
            ],
            "auto_suggest": True,
        },
    )
    assert create.status_code == 200
    session_id = create.json()["session_id"]
    assert create.json()["alignment"]["overall_alignment_display"] == "0%"

    # Student A introduces "proper fraction" -> auto-suggestion created, alignment still 0%.
    m1 = client.post(
        f"/api/sessions/{session_id}/messages",
        json={
            "speaker_id": "student_a",
            "role": "human",
            "text": "A proper fraction is smaller than one.",
        },
    )
    assert m1.status_code == 200
    m1_body = m1.json()
    assert [m["concept_id"] for m in m1_body["extracted_matches"]] == ["proper_fraction"]
    assert m1_body["suggestion_created"] is not None
    assert m1_body["state"]["alignment"]["overall_alignment_display"] == "0%"

    # Trying to create a second suggestion while one is pending returns 409 Conflict.
    dup = client.post(
        f"/api/sessions/{session_id}/suggestions",
        json={"concept_id": "numerator"},
    )
    assert dup.status_code == 409

    # Student B confirms with exact "Yes" -> 2 distinct humans agreed -> confirmed & 100%!
    m2 = client.post(
        f"/api/sessions/{session_id}/messages",
        json={
            "speaker_id": "student_b",
            "role": "human",
            "text": "Yes",
        },
    )
    assert m2.status_code == 200
    state = m2.json()["state"]
    assert state["pending_suggestion"] is None
    assert state["alignment"]["overall_alignment_display"] == "100%"
    assert state["alignment"]["eligible_concept_count"] == 1


def test_frontend_index_is_served_without_glossary_editor() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "Multi-party Lexical Alignment" in html
    assert "Overall Lexical Alignment" in html
    assert "Rejected Suggestions" in html
