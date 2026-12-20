"""Feedback + failed-question logging (JSONL) and the admin summary."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


class FeedbackStore:
    """Append-only JSONL store for answers, feedback and failed questions.

    Two files live side by side:
    - ``feedback.jsonl``  every thumbs up/down from users
    - ``failed_questions.jsonl``  refusals and low-confidence answers, which
      is exactly what an admin needs to see to improve the knowledge base.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.feedback_path = self.directory / "feedback.jsonl"
        self.failed_path = self.directory / "failed_questions.jsonl"

    @staticmethod
    def _append(path: Path, record: dict) -> dict:
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def log_feedback(
        self,
        *,
        question: str,
        answer: str,
        rating: str,
        citations: list[str] | None = None,
        comment: str = "",
    ) -> dict:
        if rating not in {"up", "down"}:
            raise ValueError("rating must be 'up' or 'down'")
        record = self._append(
            self.feedback_path,
            {
                "question": question,
                "answer": answer,
                "rating": rating,
                "citations": citations or [],
                "comment": comment,
            },
        )
        if rating == "down":
            self._append(
                self.failed_path,
                {
                    "question": question,
                    "reason": "negative_feedback",
                    "answer": answer,
                    "citations": citations or [],
                    "comment": comment,
                },
            )
        return record

    def log_failed(
        self,
        *,
        question: str,
        reason: str,
        best_score: float | None = None,
        citations: list[str] | None = None,
    ) -> dict:
        return self._append(
            self.failed_path,
            {
                "question": question,
                "reason": reason,
                "best_score": best_score,
                "citations": citations or [],
            },
        )

    def failed_questions(self, limit: int = 100) -> list[dict]:
        return self._read(self.failed_path)[-limit:][::-1]

    def feedback(self, limit: int = 100) -> list[dict]:
        return self._read(self.feedback_path)[-limit:][::-1]

    def admin_summary(self) -> dict:
        feedback = self._read(self.feedback_path)
        failed = self._read(self.failed_path)
        ratings = Counter(r.get("rating") for r in feedback)
        reasons = Counter(r.get("reason") for r in failed)
        total_rated = ratings.get("up", 0) + ratings.get("down", 0)
        return {
            "feedback_total": len(feedback),
            "thumbs_up": ratings.get("up", 0),
            "thumbs_down": ratings.get("down", 0),
            "satisfaction_rate": (
                round(ratings.get("up", 0) / total_rated, 4) if total_rated else None
            ),
            "failed_total": len(failed),
            "failed_by_reason": dict(reasons),
            "recent_failed_questions": self.failed_questions(limit=20),
        }
