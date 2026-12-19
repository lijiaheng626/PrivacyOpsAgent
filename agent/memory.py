from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from app import db
from .guard import extract_terms, scan_knowledge

REQUIRED_REVIEW_CHECKS = frozenset(
    {"relevance", "source", "applicability", "sensitive_information", "prompt_injection"}
)


class MemoryService:
    """Controlled long-term memory with candidate staging, risk scanning, approval, and recall."""

    def __init__(self, max_active: int = 50) -> None:
        self.max_active = max_active

    @staticmethod
    def _load(row_json: str) -> Dict[str, Any]:
        return json.loads(row_json)

    @staticmethod
    def _save(memory: Dict[str, Any]) -> None:
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (id, status, data_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    memory["id"],
                    memory["status"],
                    json.dumps(memory, ensure_ascii=False, sort_keys=True),
                    memory["updated_at"],
                ),
            )

    def get(self, memory_id: str) -> Dict[str, Any]:
        with db.connect() as conn:
            row = conn.execute("SELECT data_json FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            raise KeyError(f"记忆不存在：{memory_id}")
        return self._load(row["data_json"])

    def list_all(self) -> Dict[str, Any]:
        with db.connect() as conn:
            rows = conn.execute("SELECT data_json FROM memories ORDER BY updated_at DESC").fetchall()
        items = [self._load(row["data_json"]) for row in rows]
        grouped: Dict[str, List[Dict[str, Any]]] = {
            "active": [],
            "candidate": [],
            "quarantined": [],
            "superseded": [],
        }
        for item in items:
            bucket = item.get("status", "candidate")
            grouped.setdefault(bucket, []).append(item)
        return {
            **grouped,
            "active_count": len(grouped["active"]),
            "max_active": self.max_active,
        }

    def create(
        self,
        *,
        title: str,
        summary: str,
        content: str,
        reason: str = "agent_reflection",
        source_ref: Optional[str] = None,
        source_type: str = "manual",
        applicability: str = "privacy_workflow",
        supersedes_id: Optional[str] = None,
        preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        stamp = db.now_iso()
        previous = self.get(supersedes_id) if supersedes_id else None
        if previous and previous["status"] not in {"active", "quarantined"}:
            raise ValueError("只能修订 active 或 quarantined 状态的记忆")

        mem_id = uuid.uuid4().hex[:12]
        risk_flags = scan_knowledge("\n".join((title, summary, content)))
        memory: Dict[str, Any] = {
            "id": mem_id,
            "title": title.strip()[:120] or "Privacy Memory",
            "summary": summary.strip()[:300],
            "content": content.strip(),
            "created_at": stamp,
            "updated_at": stamp,
            "revision": int(previous.get("revision", 0)) + 1 if previous else 1,
            "lineage_id": previous.get("lineage_id", previous["id"]) if previous else mem_id,
            "supersedes_id": supersedes_id,
            "source_ref": (source_ref or reason).strip(),
            "source_type": source_type,
            "applicability": applicability.strip(),
            "preferences": preferences or {},
            "risk_flags": risk_flags,
            "status": "candidate",
            "review": None,
            "last_update_reason": reason,
        }
        self._save(memory)
        return memory

    def propose_from_task(self, task_id: str, task: Dict[str, Any], result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Reflect on a completed privacy task and stage a candidate memory for user review."""
        dedup_key = f"memory_proposed:{task_id}"
        if db.get_kv(dedup_key, False):
            return None

        plan = task.get("plan") or {}
        intent = plan.get("intent", "face_privacy")
        mode = plan.get("protection_mode", "blur")
        strength = int(plan.get("protection_strength", 27))
        retries = int(result.get("retries", 0))
        effective_strength = min(61, strength + retries * 14) if retries else strength
        goal = str(task.get("goal") or "").strip()

        if intent == "metadata_only":
            title = "仅清理元数据偏好"
            summary = f"需求“{goal[:40]}”采用仅剥离 EXIF/GPS 方案，保留人脸像素。"
        else:
            title = f"人脸保护偏好：{mode} (强度 {effective_strength})"
            summary = (
                f"面对类似“{goal[:40]}”需求时，采用 {mode}（最终强度 {effective_strength}）"
                f"并强制剥离 EXIF/GPS。"
            )

        content = (
            f"来源任务 {task_id[:8]}：用户目标「{goal[:200]}」。"
            f"最终有效方案：intent={intent}, mode={mode}, strength={effective_strength}, "
            f"retries={retries}, metadata_clean={result.get('metadata_removed', True)}。"
        )
        candidate = self.create(
            title=title,
            summary=summary,
            content=content,
            reason="post_task_reflection",
            source_ref=task_id,
            source_type="task",
            applicability=goal[:120] or "general_image_privacy",
            preferences={
                "intent": intent,
                "mode": mode,
                "strength": effective_strength,
            },
        )
        db.set_kv(dedup_key, True)
        return candidate

    def approve(self, memory_id: str, *, reviewer: str, checks: Dict[str, bool]) -> Dict[str, Any]:
        if not reviewer.strip():
            raise ValueError("必须填写审核人")
        if not REQUIRED_REVIEW_CHECKS.issubset(checks) or not all(checks[k] is True for k in REQUIRED_REVIEW_CHECKS):
            raise ValueError("必须完成全部 5 项安全核查且均为 true")

        memory = self.get(memory_id)
        if memory["status"] != "candidate":
            raise ValueError("只能审核处于 candidate 状态的记忆")

        risk_flags = scan_knowledge("\n".join(str(memory.get(k) or "") for k in ("title", "summary", "content")))
        memory["risk_flags"] = risk_flags
        if any(risk_flags.values()):
            raise ValueError("检测到潜在敏感信息或提示注入风险，禁止激活；请先隔离或修改")

        if memory.get("source_type") == "task" and db.get_task(str(memory.get("source_ref"))) is None:
            raise ValueError("来源任务不存在，无法验证记忆出处")

        stamp = db.now_iso()
        previous_id = memory.get("supersedes_id")
        if previous_id:
            prev = self.get(previous_id)
            if prev["status"] not in {"active", "quarantined"}:
                raise ValueError("被替代的旧版记忆已失效")
            prev.update(status="superseded", replaced_by_id=memory_id, updated_at=stamp)
            self._save(prev)

        memory.update(
            status="active",
            review={"reviewer": reviewer.strip(), "checks": checks, "reviewed_at": stamp},
            updated_at=stamp,
        )
        self._save(memory)
        self._enforce_capacity()
        return memory

    def quarantine(self, memory_id: str, *, reason: str) -> Dict[str, Any]:
        if not reason.strip():
            raise ValueError("隔离记忆必须提供原因")
        memory = self.get(memory_id)
        if memory["status"] not in {"candidate", "active"}:
            raise ValueError("只能隔离 candidate 或 active 状态的记忆")
        memory.update(status="quarantined", quarantine_reason=reason.strip(), updated_at=db.now_iso())
        self._save(memory)
        return memory

    def _enforce_capacity(self) -> None:
        active = self.list_all()["active"]
        if len(active) <= self.max_active:
            return
        # Keep newest max_active records, supersede overflow
        for overflow in active[self.max_active :]:
            overflow.update(status="superseded", updated_at=db.now_iso(), last_update_reason="capacity_limit")
            self._save(overflow)

    def recall(self, query: str, *, limit: int = 5) -> List[Dict[str, Any]]:
        """Recall top-K reviewed active memories matching query without leaking unapproved candidates."""
        active = [m for m in self.list_all()["active"] if m.get("review")]
        if not active:
            return []
        q_terms = extract_terms(query)
        if not q_terms:
            return active[:limit]

        scored: List[tuple[float, Dict[str, Any]]] = []
        for mem in active:
            title_terms = set(extract_terms(mem.get("title", "")))
            body_terms = set(extract_terms(" ".join((mem.get("summary", ""), mem.get("content", ""), mem.get("applicability", "")))))
            score = 0.0
            for term in q_terms:
                if term in title_terms:
                    score += 2.0
                elif term in body_terms:
                    score += 1.0
            if score > 0:
                scored.append((score, mem))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["updated_at"]), reverse=False)
        if not scored:
            # Fallback to most recent reviewed active preference if query has zero term overlap
            return active[: min(2, limit)]
        return [item for _, item in scored[:limit]]

    def render_recall_context(self, query: str, *, limit: int = 5) -> str:
        recalled = self.recall(query, limit=limit)
        if not recalled:
            return ""
        lines = []
        for item in recalled:
            prefs = json.dumps(item.get("preferences") or {}, ensure_ascii=False)
            lines.append(f"- [{item['id']}] {item['title']}: {item['summary']} (prefs={prefs})")
        return "\n".join(lines)[:2400]
