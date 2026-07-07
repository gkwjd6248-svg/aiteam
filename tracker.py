from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class Tracker:
    """Small JSONL experiment logger for training scripts."""

    def __init__(self, run_name: str, runs_dir: str | Path = "runs") -> None:
        self.run_name = run_name
        self.runs_dir = Path(runs_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_run_name = self._safe_name(run_name)
        self.run_dir = self.runs_dir / f"{timestamp}_{safe_run_name}"
        self.artifacts_dir = self.run_dir / "artifacts"

        self.artifacts_dir.mkdir(parents=True, exist_ok=False)
        self.events_path = self.run_dir / "events.jsonl"
        self._events_file = self.events_path.open("a", encoding="utf-8")

    def log(self, data: dict[str, Any]) -> None:
        event = {"ts": time.time(), **data}
        self._events_file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._events_file.flush()

    def log_params(self, params: dict[str, Any]) -> None:
        self._write_json(self.run_dir / "params.json", params)

    def log_artifact(self, name: str, obj: Any) -> None:
        artifact_name = self._safe_name(name)
        self._write_json(self.artifacts_dir / f"{artifact_name}.json", obj)

    def finish(self, status: str = "completed") -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("status must be 'completed' or 'failed'")

        self._write_json(
            self.run_dir / "status.json",
            {
                "status": status,
                "finished_at": time.time(),
            },
        )
        self.close()

    def close(self) -> None:
        if not self._events_file.closed:
            self._events_file.close()

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @staticmethod
    def _safe_name(value: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
        return safe.strip("._") or "run"
