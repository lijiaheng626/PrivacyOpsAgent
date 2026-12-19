# PrivacyOps Agent

[中文详解](README.zh-CN.md) · [Quick start](#quick-start) · [API walkthrough](#api-walkthrough) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Model settings](#model-settings) · [Troubleshooting](#troubleshooting)

**A local FastAPI service for reviewing and executing photo privacy requests.** Ask it to remove EXIF information, blur faces, or pixelate a group photo. Review the proposed scope, approve the operation, then inspect the output and the tool receipts behind it. The default workflow runs without an API key or a downloaded dataset.

> **“Blur the bystanders, but leave me in the photo.”** The detector can locate faces. It cannot tell which one is you. In the conversational workflow the planner asks you to choose a supported scope before proposing any edits. The backend, not the model, selects the file that can be released.

| Goal | Where to start |
| --- | --- |
| See a complete run without a personal photo | Start the server and run the [synthetic example](#api-walkthrough). |
| Check what happens when the wrong image is selected | Read the [delivery checks](#delivery-checks) and run the regression test. |
| Understand what the 60 cases actually measure | See [evaluation](#evaluation), including the three cases where refusal is the correct result. |

The console is in Chinese. The examples below use the exact phrases recognized by the offline planner. **Use one local process on loopback only.** There is no authentication or automatic cleanup of uploaded photos. Review the image yourself before sharing it.

## Quick start

Run from the repository root with Python 3, Bash and a virtual environment. The examples were checked on macOS with Python 3.9.6. For a new environment, use Python 3.11 and the [declared dependencies](requirements.txt). Initial package installation needs a package source; the rules workflow itself uses no model service.

```bash
git clone https://github.com/lijiaheng626/PrivacyOpsAgent.git
cd PrivacyOpsAgent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PRIVACYOPS_USE_AGENTOPS=0 PRIVACYOPS_PLANNER=rules bash start_local.sh
curl -fsS http://127.0.0.1:8877/api/health
```

An existing checkout needs only the setup steps it is missing. Cloning a private repository requires access. Check that `status` is `ok`, `planner.mode` is `rules` and `session_mode` is `rules`. These are configuration indicators, not a successful provider call. Open the [console](http://127.0.0.1:8877/) or [interactive API reference](http://127.0.0.1:8877/docs). Run `bash stop_local.sh` when finished.

### Which entry point?

| | Conversational workbench | Single task (V2) |
| --- | --- | --- |
| Console | **多轮对话式 Agent 工作台** | **创建隐私处理任务** |
| Submit | `POST /api/sessions` then `POST /api/sessions/{sid}/messages` with `message` and an initial `file` | `POST /api/tasks` with `goal` and `file`; returns `202` |
| Ambiguous request | Reply in the same session **without** a new file | Clarify the goal and submit a new task |
| Decide | `POST /api/sessions/{sid}/approval`; the request waits for execution on approval | `POST /api/tasks/{tid}/decision`; execution runs in the background |
| Default tool budget | 15 per task, including planning | 8 per task |
| Execution | Planner, Executor, Verifier and the delivery checks below | Structured intent followed by a fixed tool sequence; no separate Verifier agent |

**Try it in the console.** In the conversational workbench, use a test photo you have permission to process. Send `只保护路人，保留我` (protect bystanders only). When asked, reply `保护全部人脸，用马赛克` (pixelate all detected faces). Check the scope and number of regions before choosing **批准并调度执行**. If the plan has no face boxes, the output is only a metadata-cleaned copy. Reject the plan if the detected scope is wrong.

## API walkthrough

The following block runs against the local server in a second Bash or zsh terminal from the project root. It uses [the evaluation fixture](app/eval_agents.py): a 96 × 96 PNG with one synthetic EXIF tag and **no faces**. It checks offline mode, exercises clarification, explicitly approves **metadata removal only**, and reads the delivered image back. It creates a local session and task; no original photo is required.

```bash
(
set -euo pipefail
py=.venv/bin/python
base="http://127.0.0.1:${PRIVACYOPS_PORT:-8877}/api"
call() { curl -q --noproxy '*' -fsS "$@"; }

call "$base/health" | "$py" -c '
import json, sys
if json.load(sys.stdin)["session_mode"] != "rules":
    sys.exit("Stop the server and restart it in rules mode first.")'

sid=$(call -X POST "$base/sessions" | "$py" -c 'import json,sys; print(json.load(sys.stdin)["id"])')
session="$base/sessions/$sid"

"$py" -c 'import sys; from app.eval_agents import _synthetic_png_bytes; sys.stdout.buffer.write(_synthetic_png_bytes()[0])' |
  call -F 'file=@-;filename=sample.png;type=image/png' --form-string 'message=只保护路人，保留我' "$session/messages" |
  "$py" -c 'import json,sys; print(json.load(sys.stdin)["outcome"]["status"])'

call --form-string 'message=仅清理元数据' "$session/messages" | "$py" -c '
import json, sys
r = json.load(sys.stdin)["outcome"]
print(r["status"], r["plan"]["intent"])
if (r["status"], r["plan"]["intent"]) != ("waiting_approval", "metadata_only"):
    sys.exit("Unexpected plan")'

call -H 'Content-Type: application/json' -d '{"decision":"approve"}' "$session/approval" |
  "$py" -c 'import json,sys; print(json.load(sys.stdin)["task"]["status"])'

task=$(call "$session" | "$py" -c 'import json,sys; print(json.load(sys.stdin)["task"]["id"])')
echo "Task: $task"
call "$base/tasks/$task/output" | "$py" -c '
import io, sys
from PIL import Image
with Image.open(io.BytesIO(sys.stdin.buffer.read())) as image:
    print(image.format, image.size, "EXIF:", len(image.getexif()))'
call "$base/tasks/$task/audit/verify" | "$py" -c 'import json,sys; print("Audit:", json.load(sys.stdin)["valid"])'
)
```

Expected output (the ID changes):

```text
needs_clarification
waiting_approval metadata_only
completed
Task: <task-id>
PNG (96, 96) EXIF: 0
Audit: True
```

The session ID identifies the conversation. The task ID identifies one upload and its artifacts. Uploading a new file starts a new task in that session. If an HTTP request succeeded but processing did not, inspect `task.status` and `task.error`. A successful HTTP response alone does not prove that an image was released.

## Architecture

The three roles are separate tool permissions and conversation contexts, not three different models voting. The [coordinator](agent/coordinator.py) controls the sequence. Within each role, the [runtime](agent/runtime.py) sends the available tool schemas, executes requested calls, and returns observations until the role produces a result or hits its step limit. A deterministic client fills the same decision slot in offline mode.

```mermaid
flowchart TD
    U["Upload + request"] --> P["Planner: inspect and detect"]
    P -->|Scope unclear| Q["Ask the user"]
    Q -->|Reply| P
    P -->|Plan admitted| A{"User approves?"}
    A -->|No| R["Rejected"]
    A -->|Yes| E["Executor: clean copy and optional mask"]
    E --> V["Verifier: check the expected file"]
    V -->|Retry requested, budget left| E
    V -->|Final result| G{"Backend checks receipts and file bytes"}
    G -->|Pass| C["Publish output and stage candidates"]
    G -->|Fail| F["No download or learning candidate"]
```

| Role | Tools available | Decision that stays in the backend |
| --- | --- | --- |
| Planner | `inspect_media`, `detect_faces` | Derive boxes from detector results, enforce metadata removal, check the plan against remaining budget and obtain approval. |
| Executor | `strip_metadata` / `prepare_private_copy`, `apply_face_protection`, `verify_privacy` | Resolve paths, validate calls and record results. An Executor check alone cannot release a file. |
| Verifier | `verify_privacy`, `inspect_media` | Run a fresh check without the receipt cache. The coordinator limits retries and makes the release decision. |

The [policy](agent/policy.py) and [registry](agent/tool_registry.py) validate role permissions, workspace paths, read-before-write requirements and parameters. The defaults are 12 model steps per role invocation, 15 tool calls per conversational task, and a 30-second wait per tool. The plan estimate is not a reservation for retries. Timing out a worker thread does not forcibly stop an in-progress OpenCV or Pillow operation.

[Detection](tools/detect.py) uses OpenCV's bundled Haar cascades for frontal and profile views, including a flipped view. Overlapping boxes are deduplicated at IoU 0.35. [Protection](tools/protect.py) expands the regions and applies an elliptical mask with `blur`, `pixelate` or `solid`. Strength is bounded to 5–61. Under the rules client, residual detection below strength 55 requests a stronger pass (e.g. 15 → 29); the coordinator permits at most one retry.

### Delivery checks

Suppose a mask was written correctly, but the Executor reports `private_copy.png` as the final image. Both files exist. Checking only for a successful tool call would accept the wrong file.

```text
workspaces/<task_id>/
├── input/source.<ext>       original upload, not overwritten
└── output/
    ├── private_copy.png     EXIF-clean RGB copy; may still show faces
    ├── protected.png        masked copy, when the plan has face boxes
    └── report.md            local processing report
```

1. **Choose the expected file.** If the approved plan contains face boxes, only `protected.png` qualifies. With no boxes, `private_copy.png` is expected. A conflicting model declaration fails the final check.
2. **Follow the receipts.** Each receipt is a tool's recorded return value. Compare the upload hash and path to the copy step. For a masked task, check that the masking tool used that copy, reported the expected count, mode and current strength, and wrote the expected path.
3. **Require fresh verification.** The last Verifier pass must have a successful `verify_privacy` receipt for that input and output. Require clean EXIF, no redetected faces when boxes were requested, and an explicit pass without a retry request. Model-authored JSON is insufficient.
4. **Recompute the file hashes before completion.** On a mismatch, mark the task failed and withhold output and report links. Do not stage a Memory or Skill from the run. Failure does not erase intermediate files. On success the output digest appears in `result.evidence.output_sha256`.

The [regression test](tests/test_p0_p1_upgrades.py) simulates a wrong output declaration, verification of the wrong copy, and a file change between verification and completion:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_p0_p1_upgrades.py' -k artifact_path -v
```

These checks establish **which bytes passed the completion check**. The [download handler](app/main.py) later serves the stored path without hashing it again. The [verification tool](tools/verify.py) reuses the detector family: a face missed in both passes will not be discovered by a hash check. Neither a clean EXIF result nor a low redetection count proves anonymity.

### Recovery and trace

[SQLite in WAL mode](app/db.py) stores tasks, approvals, tool calls, events, conversation messages, step records and checkpoints in `data/privacyops.db`. Images and reports stay in the task workspace. Use `GET /api/tasks/{tid}` for `calls`, `steps`, `checkpoint` and the most recent events.

- **Interrupted execution.** Startup inspects up to 200 recent tasks. The [engine](app/engine.py) can restart planning or resume approved work. The coordinator re-enters the saved phase and can reuse successful receipts keyed by task, tool and normalized arguments. A crash between a file write and recording the receipt can still repeat work. It does not restore a running Python stack.
- **Long conversations.** The [context manager](agent/context.py) combines role instructions, task state and a window of up to 20 messages. It trims long tool text first, summarizes older messages, then cuts older context if necessary. The default 24,000 input-token target is an estimate, not a billing figure.
- **Audit.** Each event includes the preceding event hash. `GET /api/tasks/{tid}/audit/verify` checks chain consistency. This is a separate check from image digest verification. A locally stored chain cannot prove that the tail was never removed or the whole chain rewritten.

Reproduce a simulated interruption after masking and inspect the test's `tool_cache_hit` assertions in [test_evolution.py](tests/test_evolution.py):

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_evolution.py' -k checkpoint -v
```

### How preferences become reusable

A completed session can propose a [Memory](agent/memory.py) for a preference such as pixelation. A [Skill](agent/skill_learning.py) describes a repeated workflow. Tool sets are grouped by Jaccard similarity (intersection divided by union, threshold 0.8). Two successful examples make a candidate `ready` for review, not active. Set similarity ignores order and arguments.

Review relevance, source, applicability, sensitive information and prompt injection before approval or promotion. [Rule-based scanning](agent/guard.py) helps flag candidates. The local UI submits all five checks together under a local reviewer name; this is not authenticated review. A promoted skill can be disabled or quarantined. These records supply context for future planning, not model weight updates.

## Evaluation

Run offline in a clean shell from the repository root. The second command writes a local report and replaces any prior report at that path.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m app.eval_agents --output benchmarks/agent_eval_60.json
```

**47 automated tests** cover tools, the two HTTP paths, mocked model calls, policy enforcement, interrupted execution and delivery failures. The separate [scenario harness](app/eval_agents.py) uses 10 cases each for standard protection, metadata only, conflicting instructions, clarification, residual detections and guardrails. It uses deterministic decisions and synthetic detector results.

| Offline mode | Cases passed | False accepts¹ | Recovered by retry | Clarifications resolved |
| --- | ---: | ---: | ---: | ---: |
| `legacy_rules` | 31/60 | 17 | 0 | 0 |
| `single_agent` | 50/60 | 10 | 0 | 10 |
| `multi_agent` | 60/60 | 0 | 7 | 10 |

¹ Counts use each baseline's scripted checks. **60/60 does not mean 60 images were released.** In the ten residual cases, seven improve on retry and three must fail without releasing an output or staging learning candidates. That group accounts for the entire ten-case difference. The single-agent baseline lacks the same retry and rejection logic, so these numbers do not isolate the effect of splitting roles, measure live language understanding, or estimate real-world face recall.

### Live model sample

One recorded `deepseek-flash` run used the [opt-in multi-agent check](app/live_multi_agent_check.py). It made real model calls, but supplied synthetic face boxes and a controlled first-pass residual. The retry scenario raised strength from 15 to 29, produced zero EXIF entries and passed the event-chain check. A second request stopped for clarification before writing an output.

| Scenario | Role | Calls | Prompt tokens | Completion tokens | Total tokens | LLM time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Retry | Planner | 2 | 1,801 | 189 | 1,990 | 1,167.99 ms |
| Retry | Executor | 8 | 13,900 | 570 | 14,470 | 5,276.07 ms |
| Retry | Verifier | 4 | 5,344 | 303 | 5,647 | 2,077.31 ms |
| **Retry total** | | **14** | **21,045** | **1,062** | **22,107** | **8,521.37 ms** |
| Clarification | Planner | 2 | 1,777 | 181 | 1,958 | 1,684.25 ms |

The Executor accounted for 65.5% of tokens **in this retry trace**. Repeated tool schemas and prior messages make it worth comparing the current loop with deterministic execution after planning. This was not a controlled cost comparison. Rule-mode telemetry is not API usage.

## Model settings

The default client needs neither an account nor a sibling repository. **Live calls send text to a provider and can incur charges.** Stop the existing server before switching modes. The startup script will not reconfigure a running process.

| Start command | Single task | Conversation |
| --- | --- | --- |
| `PRIVACYOPS_USE_AGENTOPS=0 PRIVACYOPS_PLANNER=rules bash start_local.sh` | Rules | Rules |
| `bash start_local.sh --agentops` | DeepSeek via sibling configuration | Rules |
| `bash start_local.sh --agentops-all` | DeepSeek via sibling configuration | DeepSeek tool calls |
| `bash start_local.sh` with explicit LLM settings below | DeepSeek structured intent | Chat completions with tools |

**Sibling configuration.** The optional bridge reads DeepSeek settings from `../AgentOpsLab/.env`. It does not call another running backend. The [gateway](app/model_gateway.py) checks `AGENTOPS_LLM_PROVIDER`, `AGENTOPS_LLM_BASE_URL` and `AGENTOPS_LLM_API_KEY`. Clear session overrides before using the bridge so the [conversation client](agent/model_client.py) does not use a different endpoint, model or credential.

```bash
unset PRIVACYOPS_LLM_API_KEY PRIVACYOPS_LLM_MODEL PRIVACYOPS_LLM_BASE_URL
bash start_local.sh --agentops-all
```

**Standalone DeepSeek.** Supply `PRIVACYOPS_LLM_API_KEY` privately through your environment or secret manager first. Select a model available to your account. The project does not load a local `.env` automatically. Do not paste a key into the repository, screenshots or a shell command saved in history.

```bash
unset PRIVACYOPS_LLM_BASE_URL
export PRIVACYOPS_USE_AGENTOPS=0
export PRIVACYOPS_PLANNER=llm
export PRIVACYOPS_LLM_MODEL=deepseek-flash
bash start_local.sh
```

The V2 gateway uses a fixed DeepSeek endpoint. `PRIVACYOPS_LLM_BASE_URL` overrides the **session client's full chat completions URL only**; it does not retarget V2. Do not mix an alternative provider's key with these two routes. For the optional live smoke test, use a clean shell with the sibling bridge configured and no session overrides, then run `.venv/bin/python -m app.live_multi_agent_check --allow-external-api`.

### What leaves the machine?

- **Offline:** the bundled rules client makes decisions locally. Uploaded files, reports and the database are still sensitive.
- **Live single task:** the gateway passes the goal, a face count and EXIF/GPS presence flags as task data. The goal itself may contain personal information.
- **Live conversation:** the model receives a richer text context. This can include history, approved preferences, task identifiers, relative paths, boxes, file digests, plans and tool observations. The image operations run locally; the client sends no image bytes. Workspace prefix cleanup is not general-purpose text redaction.

Both clients reject redirects and cap response reads at 64 KiB. Provider problems do not silently switch an LLM session to rules. Keep the service on `127.0.0.1`: the workspace checks are application controls, not OS sandboxing. The local API includes an original-image download endpoint.

## API reference

See the [routes](app/main.py), [request models](app/schemas.py) and [running OpenAPI UI](http://127.0.0.1:8877/docs). Use multipart form fields for uploads and JSON for decisions: `{"decision":"approve"}` or `{"decision":"reject","note":"Wrong scope"}`.

| Action | Route and behavior |
| --- | --- |
| Inspect a conversation | `GET /api/sessions/{sid}` returns the session, recent messages and associated task. |
| Inspect or cancel | `GET /api/tasks/{tid}` or `POST /api/tasks/{tid}/cancel`. Check the current state before retrying. |
| Resume a checkpoint | `POST /api/tasks/{tid}/resume`. This does not grant approval. |
| Stream task events | `GET /api/tasks/{tid}/stream` uses SSE. Reconnecting starts at the beginning; deduplicate by event ID. |
| Inspect files | `GET /api/tasks/{tid}/original`, `/output` or `/report` under the same task. |
| Review knowledge | `GET /api/evolution/memories` and `GET /api/evolution/skills`. Memory actions: approve or quarantine. Skill actions: promote, quarantine or toggle. |
| Run the legacy benchmark | `POST /api/benchmark` is **not** the 60-case evaluation. |

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Port in use or unexpected mode | Stop your own previous instance. Set `export PRIVACYOPS_PORT=8899` before starting and use that port for the console, health endpoint and walkthrough. |
| Upload rejected | Provide a nonempty JPEG, PNG, WebP or BMP. The upload limit is 12 MiB; image inspection checks format and a 40-million-pixel limit. |
| HTTP 409 on approval | Read the task status. For `needs_clarification` reply without a file. Only `waiting_approval` accepts a decision. |
| Output returns 404 | Inspect `status`, `error` and `calls`. Rejection, a failed check or an unfinished run may have no published result. |
| Need more detail | Inspect `data/server.out` and `data/privacyops.log` locally. Do not upload raw logs, task records, private images or provider configuration. |

For a source tour, follow [HTTP handlers](app/main.py) → [task engine](app/engine.py) → [coordinator](agent/coordinator.py) → [role definitions](agent/agents.py) → [tool registry](agent/tool_registry.py) → [verification](tools/verify.py). See the [Chinese walkthrough](README.zh-CN.md) for worked failure cases and a review checklist.
