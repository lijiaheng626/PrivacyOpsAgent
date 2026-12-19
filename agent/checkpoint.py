from __future__ import annotations

import json
from typing import Any, Dict, Optional

from app import db


class CheckpointStore:
    """Persist Agent ReAct loop boundary state so interrupted long tasks can resume cleanly."""

    def save(
        self,
        *,
        run_id: str,
        session_id: Optional[str],
        sequence: int,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        stamp = db.now_iso()
        payload = json.dumps(state, ensure_ascii=False, sort_keys=True)
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (run_id, session_id, sequence, data_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    session_id = COALESCE(excluded.session_id, checkpoints.session_id),
                    sequence = excluded.sequence,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (run_id, session_id, sequence, payload, stamp, stamp),
            )
        return {
            "run_id": run_id,
            "session_id": session_id,
            "sequence": sequence,
            "state": state,
            "updated_at": stamp,
        }

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "session_id": row["session_id"],
            "sequence": int(row["sequence"]),
            "state": json.loads(row["data_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def clone(self, source_run_id: str, target_run_id: str) -> Optional[Dict[str, Any]]:
        checkpoint = self.get(source_run_id)
        if checkpoint is None:
            return None
        state = dict(checkpoint["state"])
        state["recovered_from_run_id"] = source_run_id
        return self.save(
            run_id=target_run_id,
            session_id=checkpoint["session_id"],
            sequence=checkpoint["sequence"],
            state=state,
        )

    def delete(self, run_id: str) -> None:
        with db.connect() as conn:
            conn.execute("DELETE FROM checkpoints WHERE run_id = ?", (run_id,))
