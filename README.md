# Multi-party Lexical Alignment in Collaborative Learning with a Teachable Robot

A real-time collaborative learning web app where multiple learners talk with a teachable robot on **any topic**, confirm shared vocabulary together, and track live multi-party lexical alignment metrics.

Works **100% offline** out of the box (no paid API keys or external database needed).

---

## About This Project

### What is it?
When people learn together—especially when teaching a peer-like robot—they naturally start using the same words and phrases to describe ideas. That convergence is called **lexical alignment**.

This project is an interactive **multi-party Learning Room** where **2 or more human learners** collaborate with a **teachable robot** across **any subject** (science, math, literature, economics, coding, history, or brand-new concepts). Instead of lecturing, the robot listens, asks clarifying questions, notices when learners use related wording, and helps the group **explicitly confirm** shared vocabulary—while measuring how every participant contributes to alignment in real time.

### Why is it useful?
- **Fair multi-party tracking:** Traditional pairwise metrics miss shared expressions spoken across different addressees (e.g., *Student A → Robot*, then *Student B → Student A*). This app tracks expressions across **all** speakers and across non-adjacent turns.
- **Separates robot vs. human influence:** A robot mentioning or suggesting a term never counts as human agreement, adoption, or introducer credit.
- **Separates similarity from agreement:** Semantic matching can *suggest* that two different wordings might mean the same thing, but only **2 distinct human learners replying `Yes`** confirms a concept.
- **Subject-independent & 100% free:** Uses dynamic NLP and a local semantic/conversational engine—no paid API keys required.

### How It Works

```text
Learners & Robot chat in a Room (Speaker → Addressee)
        │
        ▼
Backend NLP Engine
  1. Longest-phrase-first extraction (prevents overlapping duplicates)
  2. Dynamic concept & definition discovery (works on any topic)
  3. Speech-act filter (questions & negations trigger hints, never adoption)
  4. Semantic similarity check (flags candidate links — NOT confirmation)
        │
        ▼
Single Pending Confirmation Card ("Yes" / "No" only)
  • Confirmed only when 2 distinct human learners agree
  • Rejected terms stay logged for the session but excluded from scores
        │
        ▼
Live Analytics & Exports
  • Overall Lexical Alignment (%) across confirmed concepts with a human introducer
  • Live multi-party metrics: IE, EsE, ER, EE, Vocabulary Overlap & Timeline
  • Saved automatically in SQLite · Synced live via WebSockets · CSV/JSON export
```

### Alignment Metrics Explained Simply

| Metric | Formula | What it tells you |
|---|---|---|
| **Overall Lexical Alignment** | Mean coverage across confirmed concepts with a human introducer (`credited humans / total humans × 100`) | How broadly confirmed vocabulary is shared among human learners (`0%` until a concept is confirmed). |
| **`IE_S`** *(Initiated Expression)* | `# shared expressions initiated by S / # shared expressions` | Who introduces shared phrases first. |
| **`EsE_S`** *(Established Expression)* | `# shared expressions established by S / # shared expressions` | Who completes all-speaker adoption of shared phrases. |
| **`ER_S`** *(Expression Repetition)* | `# tokens from S in shared expressions / # tokens from S` | How strongly a speaker reuses shared vocabulary. |
| **`EE_S`** *(Expression Establishment)* | `# tokens from S used to establish new shared expressions / # tokens from S` | How actively a speaker drives new shared vocabulary. |
| **Vocabulary Overlap** | `\|∩ Tokens\| / \|∪ Tokens\|` | Proportion of unique words used by every speaker in the room. |

### Tech Stack
- **Backend:** Python 3.10+, FastAPI, Uvicorn, WebSockets, SQLite (`sqlite3`), Pydantic
- **NLP / AI:** Pure-Python longest-phrase matcher, clause-scoped speech-act analyzer, dynamic concept extractor, local hybrid semantic similarity engine (with optional free `sentence-transformers` support)
- **Frontend:** Vanilla HTML, CSS (clean soft neumorphism), JavaScript, inline SVG charts, optional Web Speech API voice input
- **Testing:** `pytest` (50 automated unit, rule, API, persistence & WebSocket tests)

---

## Quick Start (3 Steps)

### Prerequisites
- **Python 3.10 or newer** — check with `python --version` (or `python3 --version`).
  - Don't have Python? Download it from [python.org/downloads](https://www.python.org/downloads/) (on Windows, check **"Add Python to PATH"** during setup).

---

### Option A: Windows (PowerShell)

Open PowerShell inside this project folder and run:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Install all required packages
.\.venv\Scripts\python -m pip install -r requirements.txt

# 3. Start the web app (accessible on this PC and other devices on the same Wi-Fi)
.\.venv\Scripts\uvicorn backend.app.main:app --host 0.0.0.0 --port 8085
```

Now open your browser and go to:

> **http://127.0.0.1:8085/**

---

### Option B: macOS / Linux

Open Terminal inside this project folder and run:

```bash
# 1. Create a virtual environment
python3 -m venv .venv

# 2. Install all required packages
.venv/bin/python -m pip install -r requirements.txt

# 3. Start the web app (accessible on this PC and other devices on the same Wi-Fi)
.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8085
```

Now open your browser and go to:

> **http://127.0.0.1:8085/**

---

## Running It Again Later

Once installed, you only need the last command:

- **Windows:**
  ```powershell
  .\.venv\Scripts\uvicorn backend.app.main:app --host 0.0.0.0 --port 8085
  ```
- **macOS / Linux:**
  ```bash
  .venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8085
  ```

Press `Ctrl + C` in the terminal to stop the server.

---

## Verify Everything Works (Run Tests)

- **Windows:**
  ```powershell
  .\.venv\Scripts\python -m pytest -v
  ```
- **macOS / Linux:**
  ```bash
  .venv/bin/python -m pytest -v
  ```

All **50 automated tests** should pass.

---

## 100% Free & Offline (No Paid API Keys)

This project uses **no paid APIs** and requires **no API keys**. Everything runs locally on your machine for free using the built-in semantic and conversational engine.

*(Optional)* If you want free offline dense semantic embeddings, you can install `sentence-transformers` into `.venv`—the app detects it automatically.

---

## How to Use the App

1. **Learning Room tab**
   - Pick who is speaking (`Student A`, `Student B`, `Robot`, or add more learners via **Room**).
   - Pick who they are talking to (`to All`, `to Robot`, `to Student B`, etc.).
   - Type a message (or tap the **microphone button** for voice input in Chrome/Edge).
   - When a **Pending Confirmation** card appears, only exact **`Yes`** or **`No`** resolves it. Two distinct human learners must agree to confirm a concept; the robot cannot vote.
2. **Share a Room**
   - Click **Share** to copy the room URL (`?room=<id>`) so another device on the same network can join in real time via WebSockets.
3. **Room button**
   - Create/open named rooms (saved automatically in SQLite).
   - Add 3+ learners or rename existing participants.
   - Switch the robot's alignment strategy: **Conservative**, **Balanced**, or **Mirroring**.
4. **Alignment Metrics tab**
   - View live **$IE_S$**, **$EsE_S$**, **$ER_S$**, **$EE_S$**, **Vocabulary Overlap**, and the **turn-by-turn timeline chart**.
   - Toggle **Content Words Only** to filter common stopwords.
   - Click **Export CSV** or **Export JSON** to download your session data.
5. **Word Deck button**
   - Read-only reference dictionary drawer (no editing controls).

---

## Key Rules Enforced by the Backend

- Only **one** vocabulary suggestion can be pending at a time.
- Only exact **`Yes`** / **`No`** resolves a pending suggestion; unrelated messages do not resolve it.
- A concept is **confirmed** only when **2 distinct human participants** agree (robot never counts).
- Rejected suggestions remain visible for the session but are **excluded** from alignment scores.
- If the robot introduces a term first, the **first child** who affirmatively uses/accepts it becomes the human introducer.
- Longest-phrase-first matching prevents overlapping duplicates (e.g., `"proper fraction"` does not also extract `"fraction"`).
- Questions and negative sentences never count as lexical adoption.
- **Overall Lexical Alignment** shows **`0%`** when there are no eligible confirmed concepts.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python from python.org and check **"Add Python to PATH"**, or try `py -m venv .venv` on Windows. |
| Port `8085` is already in use | Change the port, e.g., `--port 8090`, then open `http://127.0.0.1:8090/`. |
| Old UI still shows after an update | Hard-refresh your browser with `Ctrl + Shift + R` (`Cmd + Shift + R` on macOS). |
| `No module named pytest` or `uvicorn` | Make sure you ran step 2 using `.venv`'s Python (`.\.venv\Scripts\python -m pip install -r requirements.txt`). |
| Voice mic button is disabled | Voice input uses the browser Web Speech API; try **Google Chrome** or **Microsoft Edge**. |
| Want to reset saved rooms | Stop the server and delete `backend/data/sessions.db`. A fresh database is created automatically on restart. |

---

## Project Structure

```text
backend/
  app/
    main.py                 # FastAPI routes, WebSockets, exports, static serving
    models/domain.py        # Domain data models
    nlp/
      fraction_glossary.py  # Single dedicated read-only glossary file
      vocabulary_extractor.py # Longest-phrase-first token-boundary matcher
      speech_act.py         # Question/negation checks & strict Yes/No parser
      general_nlp.py        # Subject-independent dynamic concept extraction
      semantic_engine.py    # Semantic similarity + optional LLM/embeddings fallback
      teachable_robot.py    # Conversational responder & alignment strategies
    services/
      alignment_service.py  # Overall Lexical Alignment calculation
      multiparty_la.py      # Live IE, EsE, ER, EE, Overlap, timeline & pair-wise check
      session_manager.py    # Session state & rule enforcement
      storage.py            # SQLite persistence
frontend/
  index.html                # 2-tab Learning Room & Alignment Metrics UI
  styles.css                # Clean soft-neumorphic theme
  app.js                    # WebSocket client, dynamic UI, voice input, charts
  motion.js                 # Mascot eye-tracking, glider, counters, confetti
tests/                      # 50 automated unit, rule, API & WebSocket tests
.env.example                # Optional environment variables reference
requirements.txt            # Pinned Python dependencies
```
