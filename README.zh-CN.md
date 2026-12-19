# PrivacyOps Agent · 图像隐私处理与复核

[English](README.md) · [快速启动](#快速启动) · [免照片演示](#免照片演示) · [执行流程](#执行流程) · [交付校验](#交付校验) · [评测与复现](#评测与复现) · [连接模型](#连接模型) · [问题排查](#问题排查)

> **“这张合影我要发出去，只给路人打码，保留我。”**

检测器可以找到人脸，但不知道哪张脸属于你。系统会先追问处理范围，等你确认后，再在副本上执行。即使模型说“已处理”，后端仍要检查复核工具究竟看了哪份文件，才决定是否提供下载。

这是一个基于 **FastAPI、SQLite WAL、OpenCV 和 Pillow** 的本地单进程项目。默认使用离线规则，可切换为真实模型工具调用。不需要下载训练数据集。

| 想看什么 | 建议从哪里开始 |
| --- | --- |
| 没有照片，也没有模型账号 | [免照片演示](#免照片演示)：用一张带测试 EXIF 的合成图跑通对话、审批、下载与审计 |
| 关心 Agent 和普通脚本有什么区别 | [执行流程](#执行流程)：看清模型可以提议什么、哪些决定要由后端做 |
| 想验证失败时会不会发错图 | [交付校验](#交付校验)：复现错选副本、复核错图、提交前文件变化 |
| 想解释 60/60 | [评测与复现](#评测与复现)：先看为什么有 3 条必须拒绝交付 |

## 快速启动

服务没有登录鉴权或租户隔离。请只在本机回环地址运行，使用有权处理的测试图片。原图和记录不会因任务结束而自动删除。

### 1. 安装与启动

以下用 macOS / Linux 的 Bash 命令。需要 Python 3、venv 和 curl。复测环境是 macOS、Python 3.9.6；新建环境建议用 Python 3.11。首次安装需要访问软件包源，离线模式运行时不访问外部模型。

```bash
git clone https://github.com/lijiaheng626/PrivacyOpsAgent.git
cd PrivacyOpsAgent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PRIVACYOPS_USE_AGENTOPS=0 PRIVACYOPS_PLANNER=rules bash start_local.sh
curl -fsS http://127.0.0.1:8877/api/health
```

仓库为私有时，克隆需要读取权限。已有本地项目和环境就从启动命令开始。健康检查中，`status` 应是 `ok`，`planner.mode` 和 `session_mode` 均应为 `rules`。这里显示的是配置，不代表已经调用过模型。

[打开控制台](http://127.0.0.1:8877/) · [查看接口文档](http://127.0.0.1:8877/docs) · 演示结束后运行 `bash stop_local.sh`。

### 2. 选择正确的入口

| 对比 | 多轮对话式 Agent 工作台 | 创建隐私处理任务（V2） |
| --- | --- | --- |
| 适用需求 | 需要追问、人工审批、独立复核 | 明确的一次性处理 |
| 提交 | `POST /api/sessions` 创建会话，向 `/api/sessions/{sid}/messages` 提交 `message` 和首张 `file` | `POST /api/tasks` 提交 `goal` 和 `file`，返回 202 |
| 需求含糊 | 同一会话只发送补充文字 | 明确范围后重新提交任务 |
| 审批 | `POST /api/sessions/{sid}/approval`，批准请求会等待执行返回 | `POST /api/tasks/{tid}/decision`，批准后后台执行 |
| 默认工具预算 | 每个任务 15 次，含规划阶段 | 每个任务 8 次 |
| 执行逻辑 | 三个角色、独立复核、有限重试和交付校验 | 结构化意图与固定工具流程，不经过独立 Verifier |

### 3. 网页演示

1. 在「多轮对话式 Agent 工作台」新建会话，选一张测试图，发送 **只保护路人，保留我**。
2. 看到 `needs_clarification` 后，不再选文件，回复 **保护全部人脸，用马赛克**。重新上传会创建新任务。
3. 计划进入 `waiting_approval` 后，核对处理方式、范围、检测框数量，再决定是否点「批准并调度执行」。如果漏检、框数不对或不接受方案，拒绝即可。
4. 打开任务详情，对照执行轨迹、复核结果和输出。**检测框为空时，交付物只做元数据清理**，不要把它当成人脸已遮挡的照片。

## 免照片演示

下面这段命令在项目根目录的另一个 Bash 或 zsh 终端里执行。它取用[评测脚本](app/eval_agents.py)中的纯色 PNG：96 × 96 像素、一个模拟相机 EXIF 标签、没有人脸。用它可以验证即使没有人脸，含糊的范围也会触发追问。脚本只在对话为规则模式且计划是“仅清理元数据”时才提交批准。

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

预期输出如下，任务 ID 每次不同：

```text
needs_clarification
waiting_approval metadata_only
completed
Task: <task-id>
PNG (96, 96) EXIF: 0
Audit: True
```

`sid` 标识这段对话，`task_id` 标识一次图片处理。最后两行分别检查**实际下载图片的 EXIF 数量**和**数据库事件链**，不是同一项验证。要调试失败样例，请看 `task.status`、`task.error` 和 `calls`，不要只看 HTTP 200。

## 执行流程

协调器控制阶段顺序。每个角色在自己的上下文中反复执行「决策 → 调用获准的工具 → 读取结果 → 再决策」。默认规则客户端可以复现这个循环；连接模型后，工具调用才由模型提议。三个角色可以共用同一个模型，不是三个模型投票。

```mermaid
flowchart TD
    U["图片与目标"] --> P["Planner 检查图片和人脸"]
    P -->|范围不明确| Q["请求澄清"]
    Q -->|补充文字| P
    P -->|计划通过检查| A{"人工批准？"}
    A -->|拒绝| R["终止任务"]
    A -->|同意| E["Executor 生成副本并按需遮挡"]
    E --> V["Verifier 重新检查预期交付物"]
    V -->|请求重试且预算允许| E
    V -->|最终结果| G{"后端核对回执与文件"}
    G -->|通过| C["开放下载并提取候选经验"]
    G -->|失败| F["不交付、不提取候选"]
```

| 角色 | 可用工具 | 为什么要分开 |
| --- | --- | --- |
| Planner | `inspect_media`、`detect_faces` | 不提供图片写入工具。模型提议范围与方式，后端根据检测结果确定处理框、强制清理元数据并检查预算。 |
| Executor | `strip_metadata` / `prepare_private_copy`、`apply_face_protection`、`verify_privacy` | 审批后处理副本。即使执行阶段已自检，也不能自行决定发布。 |
| Verifier | `verify_privacy`、`inspect_media` | 在独立上下文中重新检查，不复用早期复核缓存。最终通过条件仍由后端判断。 |

[人脸检测](tools/detect.py)使用 OpenCV 自带的正脸和侧脸 Haar 级联分类器，侧脸还会做水平翻转检测，通过 IoU 0.35 去重。[图像处理](tools/protect.py)扩大检测区域并使用椭圆蒙版，可选模糊、马赛克和实色遮挡。强度范围为 5–61。离线规则在仍检测到人脸且当前强度低于 55 时可建议调强，如 15 → 29。协调器默认最多重试一次，持续不通过时拒绝发布。

**三种预算各管什么？** 单次角色运行默认最多 12 步；会话图片任务默认最多 15 次工具调用；单次工具等待上限为 30 秒。规划时估计的调用数不等于给所有重试预留了额度。超时结束的是等待，不保证后台线程中已经开始的图像运算立即停止。

## 交付校验

**如果工具已经完成遮挡，模型却选中了没打码的副本，会怎样？** 两张 PNG 都存在，两个处理步骤也都可能成功。因此判断条件不能只是“图片存在，工具调用成功”。

```text
workspaces/<task_id>/
├── input/source.<ext>       上传原图
└── output/
    ├── private_copy.png     去 EXIF 的 RGB 副本，可能仍有清晰人脸
    ├── protected.png        按计划遮挡后的副本
    └── report.md            本地处理报告
```

1. **按计划选文件**：计划里有处理框就只接受 `protected.png`，没有处理框则接受 `private_copy.png`。模型声明不能覆盖这个选择。
2. **衔接回执**：回执是工具实际返回并记录的结果。先核对原图路径、SHA-256 与去元数据副本，再确认遮挡工具读取的是那份副本，处理数量、模式、当前强度及输出路径符合要求。
3. **核对复核对象**：最终 Verifier 必须有成功的 `verify_privacy` 回执，输入和目标图的路径与摘要都要匹配。还需 EXIF 检查通过、有处理框时重检无残留、Verifier 明确通过且不要求重试。只有模型的 `passed: true` 不够。
4. **完成前再读磁盘**：重新计算输入、输出摘要。通过时将输出摘要记入 `result.evidence.output_sha256`；校验失败则不开放结果和报告下载，也不生成记忆或技能候选。中间文件不会因此自动删除。

[交付回归测试](tests/test_p0_p1_upgrades.py)包含三种情形：模型选错图、复核工具看错图、复核完成后到任务提交前文件发生变化。这里测试通过的含义是系统正确拒绝了交付。

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_p0_p1_upgrades.py' -k artifact_path -v
```

**边界**：摘要证明完成时核对的是同一份内容，不能证明所有人脸都被发现。[下载接口](app/main.py)按已记录的路径返回，不会逐次重算哈希。[复核](tools/verify.py)使用同类检测器，两次都漏掉的脸仍可能留在图中。请人工查看输出再分享。

## 恢复与经验复用

[SQLite WAL](app/db.py)将会话、任务、审批、消息、调用、事件与检查点保存到 `data/privacyops.db`，图片和报告保存在工作区。`GET /api/tasks/{tid}` 返回 `calls`、`steps`、`checkpoint` 和最近的事件。

- **任务中断**：[启动恢复逻辑](app/engine.py)最多查看最近 200 个任务。协调器根据阶段、批准状态和重试信息重新进入流程。按任务、工具名与规范化参数匹配成功回执，命中时记录 `tool_cache_hit`。这不是恢复整个 Python 调用栈；如果写文件后、存回执前中断，仍可能重做。
- **对话过长**：[上下文管理器](agent/context.py)组合角色指令、任务状态和最近至多 20 条对话消息。优先截短超长工具输出，再整理较早消息的摘要，必要时裁掉旧消息。默认 24,000 是输入 Token 估算目标，不是实际账单。
- **操作留痕**：事件保存上一条记录的哈希。审计接口检查前后是否衔接，不能证明本地数据从未被整体重写或截短。
- **记忆与技能**：[偏好记忆](agent/memory.py)可以记录用户倾向的处理方式。[技能候选](agent/skill_learning.py)按工具集合的交并比归组，阈值为 0.8；同类成功两次进入 `ready`，仍需审核。集合不区分调用顺序和参数，不能凭相似度直接启用。
- **审核后才召回**：核对相关性、来源、适用范围、敏感信息和提示注入。[扫描器](agent/guard.py)只提供规则检查。当前界面由本地操作者一次提交五项标记，并非实名独立复核。已发布技能可停用或隔离；这些经验作为上下文使用，不更新模型权重。

验证断点恢复：下面的[测试](tests/test_evolution.py)模拟遮挡之后中断，检查恢复事件及缓存回执。

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_evolution.py' -k checkpoint -v
```

## 评测与复现

在项目根目录、未开启外部模型的终端中运行。第二条会写入本地 JSON，覆盖该路径上的旧评测报告。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m app.eval_agents --output benchmarks/agent_eval_60.json
```

**47 项自动化测试**覆盖工具、审批、模拟模型响应、HTTP 接口、检查点与异常交付。另有[60 条离线流程用例](app/eval_agents.py)，分为标准保护、只清元数据、否定与冲突、范围澄清、残留重试和注入与护栏六组，每组 10 条。两套检查有覆盖重叠，不能简单相加。

| 离线模式 | 按预期通过 | 脚本判定误放行 | 重试后恢复 | 解决澄清 |
| --- | ---: | ---: | ---: | ---: |
| 旧规则 `legacy_rules` | 31/60 | 17 | 0 | 0 |
| 单角色 `single_agent` | 50/60 | 10 | 0 | 10 |
| 多角色 `multi_agent` | 60/60 | 0 | 7 | 10 |

**为什么 60/60 不代表 60 张图片成功脱敏？** 残留组里有 7 条应在重试后恢复，另外 3 条即使重试也不通过，正确结果是拒绝交付。单角色基线没有相同的重试和发布条件，10 条差异都来自这一组。因此不能把全部差异归功于角色拆分，也不能推断真实模型理解准确率或真实图片检测召回率。

### 真实模型样例

已有一次 `deepseek-flash` [工具编排实验](app/live_multi_agent_check.py)记录。模型调用是真实的，检测框和首轮残留为合成条件。重试样例的强度从 15 调到 29，输出 EXIF 数为 0，事件链校验通过。另一条范围含糊的请求停在澄清阶段，没有写入结果。

| Scenario | Role | Calls | Prompt tokens | Completion tokens | Total tokens | LLM time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Retry | Planner | 2 | 1,801 | 189 | 1,990 | 1,167.99 ms |
| Retry | Executor | 8 | 13,900 | 570 | 14,470 | 5,276.07 ms |
| Retry | Verifier | 4 | 5,344 | 303 | 5,647 | 2,077.31 ms |
| **Retry total** | | **14** | **21,045** | **1,062** | **22,107** | **8,521.37 ms** |
| Clarification | Planner | 2 | 1,777 | 181 | 1,958 | 1,684.25 ms |

单看这条重试轨迹，Executor 占用 14,470 / 22,107 ≈ 65.5% 的 Token。可以据此设计后续对照：固定输入与复核条件，把确定性的执行步骤改成后端直接调用，再比较用量与失败率。当前数字不是节省比例，离线规则运行也不产生模型账单。

## 连接模型

默认不需要其他项目或 API Key。开启真实模型会向外部发送文本，可能产生费用。切换前先运行 `bash stop_local.sh`，启动脚本不会给正在运行的实例换配置。

| 方式 | 单次任务 | 多轮对话 |
| --- | --- | --- |
| 快速启动中的显式离线配置 | 规则 | 规则 |
| `bash start_local.sh --agentops` | DeepSeek | 规则 |
| `bash start_local.sh --agentops-all` | DeepSeek | DeepSeek 工具调用 |
| 下方手动配置 | DeepSeek 结构化意图 | 支持工具调用的对话模型 |

**借用同级配置**：可选的桥接模式只读取 `../AgentOpsLab/.env` 里的 DeepSeek 配置，无需启动 AgentOpsLab。[网关](app/model_gateway.py)检查 `AGENTOPS_LLM_PROVIDER`、`AGENTOPS_LLM_BASE_URL` 和 `AGENTOPS_LLM_API_KEY`。建议用干净终端，先清除对话客户端的覆盖项：

```bash
unset PRIVACYOPS_LLM_API_KEY PRIVACYOPS_LLM_MODEL PRIVACYOPS_LLM_BASE_URL
bash start_local.sh --agentops-all
```

**独立配置**：先通过本机环境或密钥管理器提供 `PRIVACYOPS_LLM_API_KEY`，再选择账号可用的 DeepSeek 模型。项目不会自动加载当前目录的 `.env`。请勿把真实密钥写入文档、命令历史或截图。

```bash
unset PRIVACYOPS_LLM_BASE_URL
export PRIVACYOPS_USE_AGENTOPS=0
export PRIVACYOPS_PLANNER=llm
export PRIVACYOPS_LLM_MODEL=deepseek-flash
bash start_local.sh
```

V2 网关使用固定 DeepSeek 地址；`PRIVACYOPS_LLM_BASE_URL` 只覆盖[多轮客户端](agent/model_client.py)的完整对话接口地址。不要将其他供应商密钥与这两种入口混用。若要复现付费实验，需明确选择启用同级配置，在无覆盖项的终端运行 `.venv/bin/python -m app.live_multi_agent_check --allow-external-api`。

### 哪些数据会发送给模型？

- **离线规则**：不向外部模型发送请求。图片、日志与数据库仍可能包含个人信息。
- **单次任务接入模型**：任务数据包括用户目标、人脸数量以及 EXIF、GPS 是否存在。用户输入的姓名、地址等不会自动消失。
- **多轮对话接入模型**：文本上下文还可能包含历史消息、已批准偏好、任务 ID、相对路径、检测框、文件摘要、计划和工具观察结果。图像处理留在本机，不发送图片字节。替换工作区路径前缀不等于清除所有个人信息。

两条模型链路都拒绝重定向，限制读取响应为 64 KiB。模型调用出错时，不会自动改为离线模式继续。工作区路径限制不是操作系统级隔离；本地 API 还提供原图下载，因此请勿直接暴露到公网。

## 接口速查

完整字段见[请求模型](app/schemas.py)和[本地接口文档](http://127.0.0.1:8877/docs)。上传用 multipart 表单，审批用 JSON，例如 `{"decision":"reject","note":"请先确认遮挡范围"}`。

| 目的 | 接口与说明 |
| --- | --- |
| 查对话 | `GET /api/sessions/{sid}`，查看会话、近期消息及关联任务 |
| 查任务、停止或续跑 | `GET /api/tasks/{tid}`；同一路径追加 `/cancel` 或 `/resume` 发起 POST。恢复不能替代审批 |
| 看运行进度 | `GET /api/tasks/{tid}/stream` 使用 SSE。服务端每 0.75 秒检查新事件，重新连接从头读取，客户端按事件 ID 去重 |
| 查文件和审计记录 | 在 `/api/tasks/{tid}` 后追加 `/original`、`/output`、`/report` 或 `/audit/verify` 发起 GET |
| 管理记忆和技能 | `GET /api/evolution/memories` 和 `GET /api/evolution/skills`。记忆可批准或隔离，技能可晋升、隔离或启停 |
| 运行旧版基准 | `POST /api/benchmark` 不是前面的 60 条流程评测 |

## 问题排查

| 现象 | 先检查什么 |
| --- | --- |
| 端口被占用，或切换模式没生效 | 确认旧实例已停止。需要换端口时先执行 `export PRIVACYOPS_PORT=8899`，同步修改网页、健康检查和演示命令中的端口 |
| 图片上传失败 | 使用非空 JPEG、PNG、WebP 或 BMP。上传限制 12 MiB，图像检查还会校验格式和 4,000 万像素上限 |
| 审批返回 409 | 先看状态。`needs_clarification` 要补发文字而非重新上传；进入 `waiting_approval` 后再使用对应入口审批 |
| 下载返回 404 | 查看任务的 `status`、`error` 和 `calls`。拒绝、失败或运行中的任务可能没有可下载的结果 |
| 想定位是哪一步出错 | 在本机检查 `data/server.out` 与 `data/privacyops.log`。不要上传原始日志、任务记录、私人图片或模型配置 |

## 源码阅读路线

从一次对话出发，沿着下面三个问题读代码：

1. **有图和没有图的消息分别走哪条路？** 从 [HTTP 入口](app/main.py) 追到[任务引擎](app/engine.py)和[协调器](agent/coordinator.py)。找到“等待澄清”和“等待审批”两个状态，分别说清下一条请求需要什么数据。
2. **模型能决定什么？** 对照[角色定义](agent/agents.py)、[运行时](agent/runtime.py)和[工具注册表](agent/tool_registry.py)。如果输入已经精确指定了只清 EXIF，固定流程足够；需要理解模糊指令、承接澄清和按观察选择动作时，模型才有用。路径、预算和审批仍由代码限制。
3. **什么证据足够交付？** 从[复核工具](tools/verify.py)返回值追到协调器，再对照[失败用例](tests/test_p0_p1_upgrades.py)。试着解释：如果复核的文件名正确，但内容在任务完成前被替换，哪一次摘要比较能发现它？如果替换发生在任务完成之后呢？
