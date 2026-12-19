from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional

from app import db
from .guard import scan_knowledge
from .memory import REQUIRED_REVIEW_CHECKS

IGNORED_AUX_TOOLS = frozenset({"write_report"})


class SkillLearningService:
    """Self-evolving workflow distillation: repeated successful traces -> candidate -> reviewed Skill."""

    @staticmethod
    def _save_candidate(candidate: Dict[str, Any]) -> None:
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO skill_candidates (id, status, data_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    candidate["id"],
                    candidate["status"],
                    json.dumps(candidate, ensure_ascii=False, sort_keys=True),
                    candidate["created_at"],
                    candidate["updated_at"],
                ),
            )

    @staticmethod
    def _save_skill(skill: Dict[str, Any]) -> None:
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO skills (name, status, data_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    status = excluded.status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    skill["name"],
                    skill["status"],
                    json.dumps(skill, ensure_ascii=False, sort_keys=True),
                    skill["updated_at"],
                ),
            )

    def get_candidate(self, candidate_id: str) -> Dict[str, Any]:
        with db.connect() as conn:
            row = conn.execute("SELECT data_json FROM skill_candidates WHERE id = ?", (candidate_id,)).fetchone()
        if row is None:
            raise KeyError(f"Skill 候选不存在：{candidate_id}")
        return json.loads(row["data_json"])

    def list_candidates(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with db.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT data_json FROM skill_candidates WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, max(1, min(limit, 500))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT data_json FROM skill_candidates ORDER BY updated_at DESC LIMIT ?",
                    (max(1, min(limit, 500)),),
                ).fetchall()
        return [json.loads(r["data_json"]) for r in rows]

    def list_skills(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with db.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT data_json FROM skills WHERE status = ? ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT data_json FROM skills ORDER BY updated_at DESC").fetchall()
        return [json.loads(r["data_json"]) for r in rows]

    def _find_similar_candidate(self, tool_names: List[str]) -> Optional[Dict[str, Any]]:
        target = set(tool_names)
        if not target:
            return None
        for candidate in self.list_candidates(limit=200):
            if candidate.get("status") in {"approved", "promoted", "quarantined"}:
                continue
            existing = set(candidate.get("tool_sequence") or [])
            if existing and (len(target & existing) / len(target | existing)) >= 0.8:
                return candidate
        return None

    def learn_from_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Analyze completed task's tool sequence and cluster into a Skill candidate."""
        task = db.get_task(task_id)
        if not task or task.get("status") != "completed":
            return None

        processed_key = f"skill_learning_processed:{task_id}"
        if db.get_kv(processed_key, False):
            return None

        calls = [
            c for c in db.list_tool_calls(task_id)
            if c.get("status") == "completed" and c.get("tool_name") not in IGNORED_AUX_TOOLS
        ]
        if len(calls) < 2:
            db.set_kv(processed_key, True)
            return None

        tool_names = [str(c["tool_name"]) for c in calls]
        sig_source = "\n".join(
            f"{c['tool_name']}:{','.join(sorted((c.get('args') or {}).keys()))}"
            for c in calls
        )
        signature = hashlib.sha256(sig_source.encode("utf-8")).hexdigest()[:24]
        similar = self._find_similar_candidate(tool_names)
        if similar is not None:
            signature = similar["id"]

        stamp = db.now_iso()
        plan = task.get("plan") or {}
        result = task.get("result") or {}
        retries = int(result.get("retries", 0))
        eff_strength = min(61, int(plan.get("protection_strength", 27)) + retries * 14)

        try:
            existing = self.get_candidate(signature)
        except KeyError:
            existing = None

        if existing:
            if existing.get("status") in {"approved", "promoted", "quarantined"}:
                db.set_kv(processed_key, True)
                return None
            existing["success_count"] = int(existing.get("success_count", 1)) + 1
            existing["last_task_id"] = task_id
            existing["updated_at"] = stamp
            existing["example_task_ids"] = list(dict.fromkeys([*existing.get("example_task_ids", []), task_id]))[-8:]
            candidate = existing
        else:
            raw_title = re.sub(r"\s+", " ", str(task.get("goal") or "")).strip()
            title = (raw_title[:64] if raw_title else " -> ".join(tool_names[:4])) or "learned-privacy-skill"
            slug_base = "-".join(re.findall(r"[a-z0-9]+", title.lower())[:5]) or "privacy-skill"
            candidate = {
                "id": signature,
                "name": f"{slug_base}-{uuid.uuid4().hex[:6]}",
                "title": title,
                "description": f"基于重复成功轨迹自学习的隐私工作流：{', '.join(tool_names)}",
                "tool_sequence": tool_names,
                "tool_counts": dict(Counter(tool_names)),
                "recommended_intent": plan.get("intent", "face_privacy"),
                "recommended_mode": plan.get("protection_mode", "blur"),
                "recommended_strength": eff_strength,
                "success_count": 1,
                "first_task_id": task_id,
                "last_task_id": task_id,
                "example_task_ids": [task_id],
                "created_at": stamp,
                "updated_at": stamp,
            }

        status = "ready" if candidate["success_count"] >= 2 else "observing"
        candidate["status"] = status
        candidate["confidence"] = round(
            min(0.95, 0.35 + candidate["success_count"] * 0.2 + min(len(tool_names), 5) * 0.05),
            3,
        )
        candidate["instructions"] = self._build_instructions(candidate)
        candidate["risk_flags"] = scan_knowledge(
            "\n".join(str(candidate.get(k) or "") for k in ("title", "description", "instructions"))
        )
        self._save_candidate(candidate)
        db.set_kv(processed_key, True)
        return candidate

    @staticmethod
    def _build_instructions(candidate: Dict[str, Any]) -> str:
        steps = "\n".join(f"{i}. 调用 `{name}` 并校验输出" for i, name in enumerate(candidate["tool_sequence"], 1))
        return (
            f"适用场景：{candidate['title']}\n"
            f"推荐策略：intent={candidate['recommended_intent']}, "
            f"mode={candidate['recommended_mode']}, strength={candidate['recommended_strength']}\n"
            f"标准执行序列：\n{steps}\n"
            "失败恢复：若 verify_privacy 重检测仍见人脸，提升强度至 <= 61 后重试。"
        )

    def review_and_promote(self, candidate_id: str, *, reviewer: str, checks: Dict[str, bool]) -> Dict[str, Any]:
        if not reviewer.strip():
            raise ValueError("必须填写审核人")
        if not REQUIRED_REVIEW_CHECKS.issubset(checks) or not all(checks[k] is True for k in REQUIRED_REVIEW_CHECKS):
            raise ValueError("必须完成全部 5 项安全核查且均为 true")

        candidate = self.get_candidate(candidate_id)
        if candidate["status"] != "ready":
            raise ValueError("只有达到 ready 状态（累计成功 >= 2 次）的候选才能晋升为 Skill")

        for tid in candidate.get("example_task_ids") or []:
            t = db.get_task(str(tid))
            if not t or t.get("status") != "completed":
                raise ValueError(f"关联示例任务未完成或丢失：{tid}")

        risk_flags = scan_knowledge(
            "\n".join(str(candidate.get(k) or "") for k in ("title", "description", "instructions"))
        )
        candidate["risk_flags"] = risk_flags
        if any(risk_flags.values()):
            raise ValueError("候选 Skill 触发安全扫描警报，请隔离处理")

        stamp = db.now_iso()
        skill_name = candidate["name"]
        skill = {
            "name": skill_name,
            "title": candidate["title"],
            "description": candidate["description"],
            "instructions": candidate["instructions"],
            "tool_sequence": candidate["tool_sequence"],
            "recommended_intent": candidate["recommended_intent"],
            "recommended_mode": candidate["recommended_mode"],
            "recommended_strength": candidate["recommended_strength"],
            "source_candidate_id": candidate_id,
            "review": {"reviewer": reviewer.strip(), "checks": checks, "reviewed_at": stamp},
            "status": "active",
            "created_at": stamp,
            "updated_at": stamp,
        }
        self._save_skill(skill)

        candidate.update(status="promoted", promoted_skill=skill_name, updated_at=stamp)
        self._save_candidate(candidate)
        return skill

    def quarantine(self, candidate_id: str, *, reason: str) -> Dict[str, Any]:
        if not reason.strip():
            raise ValueError("隔离 Skill 候选必须提供原因")
        candidate = self.get_candidate(candidate_id)
        candidate.update(status="quarantined", quarantine_reason=reason.strip(), updated_at=db.now_iso())
        self._save_candidate(candidate)
        return candidate

    def toggle_skill(self, skill_name: str, enabled: bool) -> Dict[str, Any]:
        with db.connect() as conn:
            row = conn.execute("SELECT data_json FROM skills WHERE name = ?", (skill_name,)).fetchone()
        if row is None:
            raise KeyError(f"Skill 不存在：{skill_name}")
        skill = json.loads(row["data_json"])
        skill["status"] = "active" if enabled else "disabled"
        skill["updated_at"] = db.now_iso()
        self._save_skill(skill)
        return skill

    def skill_catalog(self) -> str:
        active_skills = self.list_skills(status="active")
        if not active_skills:
            return ""
        lines = []
        for sk in active_skills[:10]:
            lines.append(
                f"- {sk['name']} ({sk['title']}): mode={sk['recommended_mode']}, "
                f"strength={sk['recommended_strength']}, seq={'->'.join(sk['tool_sequence'])}"
            )
        return "\n".join(lines)[:2400]
