"""Tests for persistence, stopwords, timeline, strategy, participants, export, and WebSockets."""

from __future__ import annotations

import pathlib

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.multiparty_la import UtteranceRecord, compute_multiparty_la
from backend.app.services.session_manager import LearningSession
from backend.app.services.storage import SessionStore

client = TestClient(app)


def test_sqlite_persistence_survives_reload(tmp_path: pathlib.Path) -> None:
    db_file = tmp_path / "test_sessions.db"
    store = SessionStore(db_path=db_file)

    session = LearningSession(
        session_id="persist-room",
        human_participants=[("student_a", "Alice"), ("student_b", "Bob")],
        auto_suggest=True,
        robot_strategy="mirroring",
    )
    session.process_message("student_a", "A proper fraction is smaller than one.")
    assert session.pending_suggestion is not None
    store.save(session)

    reloaded = store.load("persist-room")
    assert reloaded is not None
    assert reloaded.robot_strategy == "mirroring"
    assert reloaded.pending_suggestion is not None
    assert reloaded.pending_suggestion.concept_id == "proper_fraction"
    assert reloaded.participants["student_a"].name == "Alice"
    assert len(reloaded.messages) == len(session.messages)


def test_stopword_filter_broadcast_flag_and_timeline() -> None:
    utterances = [
        UtteranceRecord(1, "student_a", "human", "The solar panel makes clean energy.", "all"),
        UtteranceRecord(2, "student_b", "human", "Yes, the solar panel stores energy.", "all"),
        UtteranceRecord(3, "robot", "robot", "The solar panel uses light energy.", "all"),
    ]
    raw = compute_multiparty_la(utterances, ["student_a", "student_b", "robot"], exclude_stopwords=False)
    content = compute_multiparty_la(utterances, ["student_a", "student_b", "robot"], exclude_stopwords=True)

    # All turns broadcast ("all") -> pairwise_applicable MUST be False (not misleading "Missed").
    assert raw["pairwise_applicable"] is False
    assert raw["broadcast_turn_count"] == 3
    assert raw["comparison_vs_pairwise"]["pairwise_intersection"]["count"] is None
    assert len(raw["timeline"]) == 3

    # Stopword mode should exclude pure function words like "the".
    content_exprs = {se["expression"] for se in content["shared_expressions"]}
    assert "the" not in content_exprs
    assert any("solar" in expr for expr in content_exprs)


def test_participants_strategy_export_validation_and_websocket() -> None:
    create = client.post(
        "/api/sessions",
        json={
            "session_id": "collab_room_1",
            "participants": [
                {"participant_id": "student_a", "name": "Student A"},
                {"participant_id": "student_b", "name": "Student B"},
            ],
            "auto_suggest": True,
            "robot_strategy": "balanced",
        },
    )
    assert create.status_code == 200

    # Invalid session id rejected.
    assert client.get("/api/sessions/bad!id").status_code == 400

    # Add 3rd learner and rename 1st.
    add_p = client.post(
        "/api/sessions/collab_room_1/participants",
        json={"participant_id": "student_c", "name": "Student C"},
    )
    assert add_p.status_code == 200
    assert add_p.json()["total_human_participants"] == 3

    ren = client.patch(
        "/api/sessions/collab_room_1/participants/student_a",
        json={"name": "Asha"},
    )
    assert ren.status_code == 200
    assert any(p["name"] == "Asha" for p in ren.json()["participants"])

    # Update robot strategy.
    st = client.patch(
        "/api/sessions/collab_room_1/strategy",
        json={"robot_strategy": "conservative"},
    )
    assert st.status_code == 200
    assert st.json()["robot_strategy"] == "conservative"

    # WebSocket receives live state on connect and broadcast on message.
    with client.websocket_connect("/ws/sessions/collab_room_1") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "state"
        assert init_msg["state"]["session_id"] == "collab_room_1"

        post = client.post(
            "/api/sessions/collab_room_1/messages",
            json={
                "speaker_id": "student_a",
                "role": "human",
                "addressee_id": "robot",
                "text": "Solar energy powers clean lights.",
            },
        )
        assert post.status_code == 200
        pushed = ws.receive_json()
        assert pushed["type"] == "state"
        assert len(pushed["state"]["messages"]) >= 2

    # Export CSV & JSON.
    csv_resp = client.get("/api/sessions/collab_room_1/export?format=csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "Solar energy powers clean lights." in csv_resp.text

    json_resp = client.get("/api/sessions/collab_room_1/export?format=json&exclude_stopwords=true")
    assert json_resp.status_code == 200
    assert json_resp.json()["multiparty_la"]["exclude_stopwords"] is True


def test_robot_strategy_alters_response_style() -> None:
    s_cons = LearningSession(
        session_id="strat-cons",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
        robot_replies=True,
        robot_strategy="conservative",
    )
    r_cons = s_cons.process_message("student_a", "Photosynthesis helps plants make food.")
    cons_text = r_cons.robot_messages[-1].text.lower()

    s_mir = LearningSession(
        session_id="strat-mir",
        human_participants=[("student_a", "Student A"), ("student_b", "Student B")],
        auto_suggest=False,
        robot_replies=True,
        robot_strategy="mirroring",
    )
    r_mir = s_mir.process_message("student_a", "Photosynthesis helps plants make food.")
    mir_text = r_mir.robot_messages[-1].text.lower()

    assert "photosynthesis" in mir_text
    assert cons_text != mir_text
