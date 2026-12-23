# Multi-party Lexical Alignment in Collaborative Learning with a Teachable Robot

A clean, general-purpose, real-time collaborative learning web app with a teachable robot, persistent SQLite rooms, WebSocket multi-device sync, live multi-party lexical alignment metrics, and strict human-confirmation alignment rules.

## Key Features

- **Persistent Rooms & Multi-Device Live Sync**: SQLite storage ([storage.py](backend/app/services/storage.py)) + WebSockets (`WS /ws/sessions/{id}`) + shareable `?room=<id>` links.
- **Dynamic Participants & Robot Strategy**: Add/rename 3+ learners per room and switch the robot between **Conservative**, **Balanced**, and **Mirroring** alignment strategies.
- **General-Purpose Teachable Robot**: Works across any topic ([general_nlp.py](backend/app/nlp/general_nlp.py), [semantic_engine.py](backend/app/nlp/semantic_engine.py), [teachable_robot.py](backend/app/nlp/teachable_robot.py)) with optional `OPENAI_API_KEY` / `GEMINI_API_KEY` / local `sentence-transformers` embeddings and a zero-dependency offline fallback (see [.env.example](.env.example)).
- **Live Multi-Party Alignment Metrics**: Computes $IE_S$, $EsE_S$, $ER_S$, $EE_S$, Vocabulary Overlap, broadcast vs directed pair-wise comparison, optional **Content Words Only** filter (`?exclude_stopwords=true`), and a turn-by-turn **timeline chart** ([multiparty_la.py](backend/app/services/multiparty_la.py)).
- **Strict Rule Enforcement**: Single pending suggestion, exact `"Yes"`/`"No"` resolution by 2 distinct human learners, robot-first introducer rules, longest-phrase-first matching, question/negation filtering, rejection exclusion, and `0%` alignment when no eligible confirmed concepts exist.
- **Research Exports & Voice Input**: One-click **CSV / JSON** export (`GET /api/sessions/{id}/export`) and optional Web Speech API microphone button.
- **Read-Only Reference Glossary**: Single dedicated source file ([fraction_glossary.py](backend/app/nlp/fraction_glossary.py)); no editing UI or write endpoints.

## Run Tests

```powershell
.\.venv\Scripts\python -m pytest -v
```

## Run Server

```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8085
```

Open `http://127.0.0.1:8085/`.
