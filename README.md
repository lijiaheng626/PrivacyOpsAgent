# PrivacyOps Agent

A policy-gated multi-agent runtime for image privacy workflows built with **FastAPI**, **SQLite (WAL)**, **Pillow**, and **OpenCV**. It separates untrusted LLM tool decisions from deterministic server-side safety boundaries, combining multi-step ReAct orchestration with Copy-on-Write media protection, checkpoint recovery, auditability, and human-reviewed self-evolution.

- **Multi-Agent ReAct Loop**: `CoordinatorAgent` orchestrates `Planner` (inspection, face detection, multi-turn clarification) → **Human Approval Gate** → `Executor` ↔ independent `Verifier` (output re-inspection, bounded strength-escalation retry `max_retries=1`, **cryptographic artifact-receipt binding**, and **strict fail-closed rejection**: the backend deterministically picks the deliverable from the approved plan and binds `input` → `strip_metadata` → `apply_face_protection` → `verify_privacy` → on-disk delivery by canonical path and SHA-256 digest; model-selected wrong paths, forged/skipped verification, or post-processing file tampering fail closed with zero Memory/Skill candidates staged).
- **Deterministic Policy Guard (`ExecutionPolicy`)**: Virtual task-relative workspace paths (`input/source.png`, `output/private_copy.png`, `output/protected.png`) mapped and confined locally (`workspaces/<task_id>/`), sanitized tool results (zero host filesystem paths or raw EXIF values sent to LLMs), per-agent tool allowlists, `read-before-write` enforcement, Copy-on-Write protection (`source != destination`, original untouched, EXIF/GPS unconditionally stripped), and `15-call / 30s` hard execution bounds (`AGENT_TOOL_BUDGET=15`, `TOOL_TIMEOUT_SECONDS=30`).
- **Resilience & Auditability**: Step-level `CheckpointStore` persistence and crash recovery, SHA-256 `(tool, args)` idempotent tool-call receipts, 3-stage token budget compaction (`TokenEstimator` + rolling summary), per-agent LLM call/token/latency telemetry (`planner` / `executor` / `verifier`), and SHA-256 hash-chained audit events (`prev_hash` → `event_hash`).
- **Controlled Self-Evolution**: Post-task `MemoryService` reflections and `SkillLearningService` repeated-trajectory distillation (`Jaccard >= 0.8`, `success_count >= 2`) run **only after verified completion**, are staged strictly as candidates, scanned for secrets and prompt-injection patterns (`scan_knowledge`), and never enter future prompts without explicit 5-check human approval (`approve` / `promote` / `quarantine`).
- **47 Automated Tests**: Unit, policy, fail-closed verification (including forged/skipped tool receipts and artifact path/SHA-256 mismatch blocking), zero-path-leakage LLM mock, fault-injection recovery, multi-agent retry, evolution governance, and in-process FastAPI ASGI integration tests — runnable completely offline with zero external API keys or dataset downloads.

---

## Quick Verification & Local Run

### 1. Setup & Run All 47 Automated Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Expected output:

```text
Ran 47 tests in ~4.6s
OK
```

You can also run a quick bytecode compilation check:

```bash
.venv/bin/python -m compileall -q app agent tools
```

### 2. Start / Stop the Local Web Console

```bash
bash start_local.sh                # Offline rules mode (no API key, no outbound calls)
bash start_local.sh --agentops     # Tasks (/api/tasks) use DeepSeek; Multi-Agent chat stays local rules
bash start_local.sh --agentops-all # Both Tasks and Multi-Agent chat use live DeepSeek (virtual-path sanitized)
bash stop_local.sh
```

Web UI: `http://127.0.0.1:8877` | OpenAPI: `http://127.0.0.1:8877/docs`. The server binds strictly to loopback (`127.0.0.1`). You can override the port with `PRIVACYOPS_PORT`.

### 3. Custom Live LLM Mode

To connect your own OpenAI/DeepSeek-compatible endpoint instead of the sibling `AgentOpsLab/.env` bridge, export environment variables before running `bash start_local.sh`:

```bash
export PRIVACYOPS_PLANNER=llm
export PRIVACYOPS_LLM_MODEL="<your-available-model>"
export PRIVACYOPS_LLM_API_KEY="<your-api-key>"
# Optional override (defaults to https://api.deepseek.com/chat/completions):
# export PRIVACYOPS_LLM_BASE_URL="https://api.deepseek.com/chat/completions"
bash start_local.sh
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
│   ├── eval_agents.py      # 60-case synthetic suite: legacy_rules vs single_agent vs multi_agent
│   ├── live_check.py       # Opt-in synthetic DeepSeek single-shot planning smoke test
│   ├── live_multi_agent_check.py # Opt-in synthetic DeepSeek multi-agent retry & clarification smoke test
│   ├── tools.py            # Re-export compatibility shim for tools/
│   └── static/index.html   # Local web console (chat, ReAct trace, evolution governance)
├── tests/
│   ├── test_privacyops.py         # Core tools, path guard, and hash-chain tampering (6 tests)
│   ├── test_v2.py                 # Gateway validation, budget gate, recovery, ASGI (25 tests)
│   ├── test_agent_architecture.py # Policy guard, max_steps, multi-agent retry, sessions (5 tests)
│   ├── test_evolution.py          # Memory guard, skill promotion, checkpoints, compaction (5 tests)
│   └── test_p0_p1_upgrades.py     # Fail-closed verifier, receipt/SHA-256 artifact binding, telemetry, eval (6 tests)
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

## Evaluation & Live DeepSeek Telemetry

### 1. 60-Case Synthetic Control-Plane Evaluation (`app/eval_agents.py`)

Run offline with:

```bash
.venv/bin/python -m app.eval_agents --output benchmarks/agent_eval_60.json
```

60 cases across 6 categories (`standard_protection`, `metadata_only`, `negation_and_conflict`, `ambiguous_clarification`, `residual_face_retry` [7 recoverable + 3 unrecoverable fail-closed], `adversarial_and_guardrail`):

| Mode | Passed | Success Rate | False Accepts | Retry Recovered | Clarification Resolved | Avg Tool Calls | P50 / P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_rules` | 31/60 | 51.67% | 17 | 0 | 0 | 5.17 | 0.02 / 0.02 ms |
| `single_agent` | 50/60 | 83.33% | 10 | 0 | 10 | 4.77 | 51.95 / 68.70 ms |
| `multi_agent` | **60/60** | **100.00%** | **0** | **7** | **10** | 5.88 | 95.73 / 136.65 ms |

*Notes*:
- The table above uses deterministic offline `RuleBasedModelClient` to compare **control-plane behavior** (clarification loop, negation filtering, bounded retry, fail-closed rejection, zero candidate poisoning). It is **not** a claim of live LLM semantic accuracy or OpenCV detection recall.
- Evaluation fairness: `single_agent` (`50/60`) vs `multi_agent` (`60/60`) isolates the ablation value of closed-loop verification retry + fail-closed receipt gating on the 10 `residual_face_retry` cases. A single agent wrapped in an external deterministic retry gate could recover those same cases; splitting into `Planner` / `Executor` / `Verifier` primarily enforces pre-approval read/write privilege separation and independent verification context.

### 2. Opt-In Live DeepSeek Multi-Agent Verification (`deepseek-flash`)

Verified end-to-end via `.venv/bin/python -m app.live_multi_agent_check --allow-external-api` (face boxes and first-pass residual re-detection are deterministic synthetic fixtures exercising **live DeepSeek tool-calling orchestration**, not real-world OpenCV de-identification recall):

| Scenario | Agent | Model Calls | Prompt Tokens | Completion Tokens | Total Tokens | LLM Latency |
|---|---|---:|---:|---:|---:|---:|
| **Multi-Agent + Retry** (`strength 15 → 29`, `EXIF=0`, `audit_valid=true`) | `planner` | 2 | 1,801 | 189 | 1,990 | 1,167.99 ms |
| | `executor` | 8 | 13,900 | 570 | 14,470 | 5,276.07 ms |
| | `verifier` | 4 | 5,344 | 303 | 5,647 | 2,077.31 ms |
| | **Total** | **14** | **21,045** | **1,062** | **22,107** | **8,521.37 ms** |
| **Ambiguous Subset** (`needs_clarification`, no output written) | `planner` | 2 | 1,777 | 181 | 1,958 | 1,684.25 ms |

- **Leakage check**: `host_path_leaked_in_steps = false`, `raw_exif_leaked_in_steps = false` across both scenarios.
- **Architectural takeaway**: Within the live multi-agent retry run, `executor` consumed **65.5% of total tokens (`14,470 / 22,107`)** because every tool-calling turn re-sends tool schemas and prior context. For reference, the single-shot structured-intent smoke check (`app/live_check.py`) used **375 tokens / 502.42 ms** on a simpler metadata-only task (different task scope, not an apples-to-apples optimization ratio). Keeping LLMs focused on intent planning/clarification while delegating predictable execution steps to deterministic backend code substantially reduces repeated-turn token overhead.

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
