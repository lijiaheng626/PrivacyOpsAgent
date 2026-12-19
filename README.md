# PrivacyOps Agent

A policy-gated multi-agent runtime for image privacy workflows built with **FastAPI**, **SQLite (WAL)**, **Pillow**, and **OpenCV**. It separates untrusted LLM tool decisions from deterministic server-side safety boundaries, combining multi-step ReAct orchestration with Copy-on-Write media protection, checkpoint recovery, auditability, and human-reviewed self-evolution.

- **Multi-Agent ReAct Loop**: `CoordinatorAgent` orchestrates `Planner` (inspection, face detection, multi-turn clarification) → **Human Approval Gate** → `Executor` ↔ independent `Verifier` (output re-inspection and bounded strength-escalation retry, `max_retries=1`).
- **Deterministic Policy Guard (`ExecutionPolicy`)**: Workspace path confinement (`workspaces/<task_id>/`), per-agent tool allowlists, `read-before-write` enforcement, Copy-on-Write protection (`source != destination`, original file untouched, EXIF/GPS unconditionally stripped into an isolated PNG copy), and `15-call / 30s` hard execution bounds (`AGENT_TOOL_BUDGET=15`, `TOOL_TIMEOUT_SECONDS=30`).
- **Resilience & Auditability**: Step-level `CheckpointStore` persistence and crash recovery, SHA-256 `(tool, args)` idempotent tool-call receipts, 3-stage token budget compaction (`TokenEstimator` + rolling summary), and SHA-256 hash-chained audit events (`prev_hash` → `event_hash`).
- **Controlled Self-Evolution**: Post-task `MemoryService` reflections and `SkillLearningService` repeated-trajectory distillation (`Jaccard >= 0.8`, `success_count >= 2`) are staged strictly as candidates, scanned for secrets and prompt-injection patterns (`scan_knowledge`), and never enter future prompts without explicit 5-check human approval (`approve` / `promote` / `quarantine`).
- **41 Automated Tests**: Unit, policy, fault-injection recovery, multi-agent retry, evolution governance, and in-process FastAPI ASGI integration tests — runnable completely offline with zero external API keys or dataset downloads.

---

## Quick Verification & Local Run

### 1. Setup & Run All 41 Automated Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Expected output:

```text
Ran 41 tests in ~1.8s
OK
```

You can also run a quick bytecode compilation check:

```bash
.venv/bin/python -m compileall -q app agent tools
```

### 2. Start / Stop the Local Web Console

```bash
bash start_local.sh   # Web UI: http://127.0.0.1:8877 | OpenAPI: http://127.0.0.1:8877/docs
bash stop_local.sh
```

The server binds strictly to loopback (`127.0.0.1`). You can override the port with `PRIVACYOPS_PORT`.

### 3. Optional Live LLM Mode

By default, `PRIVACYOPS_PLANNER=rules` uses a deterministic offline simulator (`RuleBasedModelClient`) so the full multi-agent control plane can be exercised without an API key. To connect an OpenAI/DeepSeek-compatible endpoint, export environment variables before running `start_local.sh`:

```bash
export PRIVACYOPS_PLANNER=llm
export PRIVACYOPS_LLM_MODEL="<your-available-model>"
export PRIVACYOPS_LLM_API_KEY="<your-api-key>"
# Optional override (defaults to https://api.deepseek.com/chat/completions):
# export PRIVACYOPS_LLM_BASE_URL="https://api.deepseek.com/chat/completions"
```

`.env.example` is provided for documentation only; the runtime does not auto-load `.env`.

**Data minimization & gateway hardening (`app/model_gateway.py`, `agent/model_client.py`)**:
- The legacy structured-intent gateway sends only the user goal text, detected face count, and boolean `has_exif` / `has_gps` flags. Raw images, bounding-box coordinates, local file paths, filenames, and EXIF values never leave the host.
- HTTP requests forbid redirects, enforce a bounded response read limit (`64 KiB`), apply request timeouts, and fail closed without silently falling back to keyword rules on provider errors or invalid JSON.

---

## Architecture & Execution Flow

```text
User (Web UI / REST API)
        │
        ▼
FastAPI Backend (app/main.py) + Session / Task Engine (app/engine.py)
        │
        ▼
CoordinatorAgent (agent/coordinator.py)
  ├─ 1. Recall approved Memory & Skill catalog (L1/L2/L3 ContextManager)
  ├─ 2. Planner Agent (ReAct loop: inspect_media → detect_faces)
  │       ├─ Ambiguous subset request (e.g., "blur passersby only") ──▶ needs_clarification (multi-turn reply)
  │       └─ Clear intent ──▶ Policy compilation + budget admission (admit_plan)
  ├─ 3. Human Approval Gate (waiting_approval)
  ├─ 4. Executor Agent (strip_metadata → apply_face_protection → verify_privacy)
  ├─ 5. Verifier Agent (independent re-inspection)
  │       └─ Metadata unclean or face still re-detected (strength < 55) ──▶ bounded retry (max_retries=1)
  └─ 6. Post-task: write_report + MemoryService candidate + SkillLearningService candidate
        │
        ▼
ToolRegistry + ExecutionPolicy (agent/tool_registry.py, agent/policy.py)
  ├─ Per-agent tool allowlists & parameter range validation
  ├─ Workspace confinement (assert_workspace_path) & Copy-on-Write (source != destination)
  ├─ read-before-write tracking & 15-call / 30s execution bounds
  └─ SHA-256 (tool, args) idempotent receipt cache
        │
        ▼
Persistence: SQLite WAL (app/db.py) + Isolated Workspaces (workspaces/<task_id>/)
  ├─ tasks, approvals, tool_calls, events (SHA-256 hash chain), media_cache
  ├─ sessions, messages, agent_steps, checkpoints, kv (rolling summaries)
  └─ memories, skill_candidates, skills
```

---

## Repository Structure

```text
PrivacyOpsAgent/
├── agent/
│   ├── agents.py           # Planner, Executor, and Verifier role specs & tool allowlists
│   ├── checkpoint.py       # Step-level CheckpointStore for crash recovery & clone
│   ├── context.py          # L1/L2/L3 ContextManager, TokenEstimator, 3-stage compaction
│   ├── coordinator.py      # Top-level multi-agent orchestrator & post-task evolution hooks
│   ├── guard.py            # Secret & prompt-injection scanner + bilingual term extractor
│   ├── memory.py           # Controlled MemoryService (candidate -> 5-check approve -> active)
│   ├── model_client.py     # OpenAICompatibleClient & offline RuleBasedModelClient
│   ├── policy.py           # ExecutionPolicy (allowlist, read-before-write, CoW, bounds)
│   ├── runtime.py          # ReAct AgentRuntime loop with max_steps guard & checkpoints
│   ├── skill_learning.py   # Repeated-trace clustering & Skill promotion lifecycle
│   ├── tool_defs.py        # Built-in JSON Schema definitions registered into ToolRegistry
│   └── tool_registry.py    # Schema export, policy check, timeout, caching, audit logging
├── tools/
│   ├── common.py           # assert_workspace_path confinement check
│   ├── inspect.py          # Format, pixel-limit, and EXIF/GPS inspection
│   ├── detect.py           # OpenCV Haar frontal+profile face detection + IoU dedup
│   ├── metadata.py         # Copy-on-Write isolated PNG copy stripping EXIF/GPS
│   ├── protect.py          # Elliptical-mask blur / pixelate / solid protection
│   ├── verify.py           # Metadata cleanliness check & re-detection proxy metric
│   └── report.py           # Markdown audit report writer
├── app/
│   ├── main.py             # FastAPI routes (tasks, sessions, resume, evolution governance)
│   ├── engine.py           # Async task lock, lifecycle orchestration, startup recovery
│   ├── db.py               # SQLite WAL schema, hash-chained audit events, persistence helpers
│   ├── config.py           # Paths, upload limits (12 MB / 40 MP), budget & timeout constants
│   ├── schemas.py          # Pydantic v2 request/response models
│   ├── planning_v2.py      # Deterministic intent-policy compiler & admit_plan gate
│   ├── model_gateway.py    # Strict JSON-mode DeepSeek adapter (V2 compatibility path)
│   ├── planner.py          # Baseline deterministic plan builder
│   ├── benchmark.py        # V1 rule-regression check runner
│   ├── eval_intents.py     # Curated 15-case intent evaluation CLI (not a held-out benchmark)
│   ├── live_check.py       # Opt-in synthetic DeepSeek planning smoke test
│   ├── tools.py            # Re-export compatibility shim for tools/
│   └── static/index.html   # Local web console (chat, ReAct trace, evolution governance)
├── tests/
│   ├── test_privacyops.py         # Core tools, path guard, and hash-chain tampering (6 tests)
│   ├── test_v2.py                 # Gateway validation, budget gate, recovery, ASGI (25 tests)
│   ├── test_agent_architecture.py # Policy guard, max_steps, multi-agent retry, sessions (5 tests)
│   └── test_evolution.py          # Memory guard, skill promotion, checkpoints, compaction (5 tests)
├── .env.example
├── requirements.txt
├── start_local.sh
└── stop_local.sh
```

---

## Key HTTP Endpoints

| Category | Method & Path | Description |
|---|---|---|
| **Health & Static** | `GET /` · `GET /api/health` | Local web console and runtime status / planner mode |
| **Conversational Agent** | `POST /api/sessions` · `GET /api/sessions/{id}` | Create or inspect a multi-turn session, messages, and step trace |
| | `POST /api/sessions/{id}/messages` | Upload image / send clarification reply to run `PlannerAgent` |
| | `POST /api/sessions/{id}/approval` | Approve or reject plan and trigger `Executor` ↔ `Verifier` |
| **Task Lifecycle & Audit** | `POST /api/tasks` · `GET /api/tasks/{id}` | Create task (V2 path) or inspect plan, tool receipts, events, checkpoint |
| | `POST /api/tasks/{id}/decision` · `POST /api/tasks/{id}/cancel` | Approve, reject, or cancel a task |
| | `POST /api/tasks/{id}/resume` | Resume an interrupted/failed task from its latest `CheckpointStore` snapshot |
| | `GET /api/tasks/{id}/original\|output\|report` | Download isolated input, processed PNG output, or Markdown report |
| | `GET /api/tasks/{id}/audit/verify` | Verify SHA-256 hash chain integrity across task audit events |
| | `GET /api/tasks/{id}/stream` | Server-Sent Events (SSE) stream of task audit events |
| **Evolution Governance** | `GET /api/evolution/memories` · `POST /api/evolution/memories` | List grouped memories or stage a new memory candidate |
| | `POST /api/evolution/memories/{id}/approve\|quarantine` | 5-check review activation (blocks flagged risks) or quarantine |
| | `GET /api/evolution/skills` | List `observing`/`ready`/`promoted` skill candidates and installed skills |
| | `POST /api/evolution/skills/{id}/promote\|quarantine` | 5-check promotion into active skills or quarantine |
| | `POST /api/evolution/skills/{name}/toggle` | Enable or disable an installed skill |

---

## Known Limitations & Claim Boundaries

This project is a **single-process local engineering demonstration**, not a hardened multi-tenant production security platform:

- **Single-process concurrency & no auth**: Binds to `127.0.0.1` using an in-memory `_active_tasks` asyncio lock and SQLite WAL; no authentication, multi-tenant isolation, or multi-worker distributed locking.
- **Application-layer path confinement, not OS sandboxing**: `assert_workspace_path` checks resolved paths against `workspaces/`, which is not a substitute for container, seccomp, or MicroVM kernel isolation.
- **Thread-timeout semantics**: `asyncio.wait_for` stops awaiting worker threads after `TOOL_TIMEOUT_SECONDS=30`, but does not forcibly terminate synchronous C-extension calls (Pillow/OpenCV) already running inside a thread.
- **Proxy privacy metric**: `face_detectability_reduction` measures re-detection changes using the same OpenCV Haar frontal+profile detector. It is a reproducible engineering proxy, not proof of robustness against modern deep face-recognition models or adversarial attacks.
- **Hash-chain audit boundary**: SHA-256 event chaining detects partial row modification or broken links, but cannot prevent full-chain rewriting or tail truncation by an actor with direct write access to the SQLite file.
- **Offline `rules` mode vs. live LLM**: Default `rules` mode uses a deterministic state-machine simulator (`RuleBasedModelClient`) to verify control-plane behavior (tool loops, clarification, policy gates, retries, evolution staging) without claiming LLM semantic generalization. Live LLM evaluation (`app/eval_intents.py --mode llm --allow-external-api`) requires user-supplied credentials and explicit opt-in.
- **Receipt caching**: Idempotent tool-call caching reuses completed SQLite receipts, which is not strictly exactly-once if a process crashes after writing a file and before committing the receipt row; outputs in this workflow are deterministic isolated copies.
