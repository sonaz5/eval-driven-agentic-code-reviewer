# Eval-Driven Agentic Code Reviewer

An autonomous, enterprise-grade agent that reviews source code and architectures, gathers evidence with independent tools, reasons through a stateful LangGraph orchestration pipeline, and continuously scores outputs against "Senior Engineer Taste" criteria using DeepEval.

Features a full-stack interactive UI powered by Streamlit and persistent thread-level state storage with SQLite.


*The Studio reviewing a snippet: structured Senior Engineer report, the agent's `search_codebase` calls, and the side-by-side diff view.*

---

## Architecture & Roadmap Status

- [x] **Phase 0** — Manual tool-calling loop baseline (`src/phase0_toolcall_agent.py`)
- [x] **Phase 1** — LangGraph stateful orchestration + self-correction loops (`src/phase1_langgraph_agent.py`)
- [x] **Phase 2** — Evaluation harness with DeepEval & senior taste metrics (`src/phase2_evaluation.py`)
- [x] **Phase 3** — Hybrid RAG retrieval (Dense Vector + BM25 Lexical + Cross-Encoder Reranker) (`src/phase3_hybrid_rag.py`)
- [x] **Phase 4** — Full Autonomous Multi-Turn Agent (`src/phase4_agent.py`)
- [x] **Phase 5** — Model Context Protocol (MCP) Client & Server Integration (`src/phase5_mcp_client.py`)
- [x] **Phase 6** — Interactive Streamlit Review Studio & Cloud Deployment (`app.py`)

---

## Core Features & Studio Interface

The autonomous studio is built on Streamlit and divided into four functional tabs, ensuring a clear separation of concerns during the code review lifecycle:

1. **Code Review & Diff View:**
   - Accepts raw Python snippets or pre-configured benchmark cases (e.g., SQL Injection, Resource Leaks).
   - Dynamically searches attached context files (uploaded via the sidebar) using a Hybrid RAG pipeline (BM25 + Sentence Transformers) to understand external function dependencies before judging the code.
   - Outputs a side-by-side Git-style Diff View comparing the original snippet with the agent's production-ready refactored code.

2. **PyTest Suite Generator:**
   - Automatically infers edge cases, boundary conditions, and happy paths.
   - Generates fully mocked, parameterized unit tests using `pytest` or `unittest` frameworks based on the reviewed code.

3. **Engineering Architecture:**
   - A transparent technical roadmap detailing the 6 phases of the project's construction, from Lexical BM25 Search (Phase 1) to LangGraph State Machines (Phase 6).

4. **Capabilities & Guide:**
   - Details the strict audit gates applied by the agent, including OWASP Top 10 security vulnerability checks, PEP 8 compliance, explicit type-hinting enforcement, and performance optimization rules.

### Speed & Reliability

- **Model failover:** if the primary Gemini model returns a transient error (503 / 429 / timeout), the app retries with short jittered delays and then switches to a backup model.
- **Fast path:** small snippets are answered with a single model call; the Hybrid RAG search tool is only attached when the provided code is large.
- **Cached search index:** repeated reviews of the same code skip re-embedding.

### Session Memory

Each review runs independently by default (faster, and earlier reviews cannot influence new ones). Enable **Remember conversation across reviews** in the sidebar to keep a persistent **Thread ID**, backed by an asynchronous SQLite checkpointer (`agent_memory.db`), so the agent remembers context across continuous interactions.

---

## Local Setup & Installation

This project is optimized for Google Gemini models. You can obtain an API key via [Google AI Studio](https://aistudio.google.com/apikey).

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/YOUR_USERNAME/autonomous-code-studio.git
cd autonomous-code-studio

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

### 2. Dependencies

```bash
pip install -r requirements.txt
```

### 3. API Key

```powershell
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your_actual_api_key_here"
```

```bash
# Linux / macOS
export GEMINI_API_KEY="your_actual_api_key_here"
```

Optional overrides (see `config.py`):

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_MODEL` | Primary model | `gemini-3.1-flash-lite` |
| `GEMINI_FALLBACK_MODELS` | Comma-separated backup models used when the primary is overloaded | `gemini-3.6-flash` |

### 4. Execution

Launch the interactive Streamlit Studio:

```bash
streamlit run app.py
```

---

## Cloud Deployment (Streamlit Community Cloud)

1. Link this repository to [share.streamlit.io](https://share.streamlit.io).
2. Set the main file path to `app.py`.
3. In **Advanced Settings -> Secrets**, provide:

```toml
GEMINI_API_KEY = "your_actual_api_key_here"
```

4. Deploy the application.
