"""Machine-readable session data for replay, diagnosis and later RSI loops."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Iterator


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


class SessionRecorder:
    def __init__(
        self,
        root: str | Path,
        session_id: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.session_id = session_id or new_session_id()
        self.session_dir = Path(root) / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.frame_count = 0
        self.event_count = 0
        self._frames = (self.session_dir / "frames.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        )
        self._events = (self.session_dir / "events.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        )
        base_metadata = {
            "session_id": self.session_id,
            "started_wall_time": time.time(),
            "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if metadata:
            base_metadata.update(metadata)
        with (self.session_dir / "metadata.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(base_metadata, handle, ensure_ascii=False, indent=2)

    def frame(self, record: dict) -> None:
        payload = {
            "frame_index": self.frame_count,
            "wall_time": time.time(),
            "monotonic_time": time.perf_counter(),
        }
        payload.update(record)
        self._frames.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._frames.flush()
        self.frame_count += 1

    def event(self, kind: str, **data) -> None:
        payload = {
            "event_index": self.event_count,
            "kind": kind,
            "wall_time": time.time(),
            "monotonic_time": time.perf_counter(),
        }
        payload.update(data)
        self._events.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._events.flush()
        self.event_count += 1

    def close(self, summary: dict | None = None) -> Path:
        payload = {
            "session_id": self.session_id,
            "frames": self.frame_count,
            "events": self.event_count,
            "ended_wall_time": time.time(),
        }
        if summary:
            payload.update(summary)
        with (self.session_dir / "summary.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        self._frames.close()
        self._events.close()
        return self.session_dir

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close(
            {
                "exception": None
                if exc is None
                else f"{exc_type.__name__}: {exc}"
            }
        )


def load_frames(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_events(path: str | Path) -> Iterable[dict]:
    return load_frames(path)
