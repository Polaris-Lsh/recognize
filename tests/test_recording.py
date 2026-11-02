import json
import tempfile
import unittest
from pathlib import Path

from claire.recording import SessionRecorder, load_events, load_frames


class RecordingTests(unittest.TestCase):
    def test_session_writes_metadata_frames_events_and_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with SessionRecorder(temp_dir, "session-test", {"camera": "x"}) as recorder:
                recorder.frame({"head_pose": [1.0, 2.0], "observed": True})
                recorder.event("mode_change", mode="world_lock")
            session_dir = Path(temp_dir) / "session-test"

            metadata = json.loads((session_dir / "metadata.json").read_text("utf-8"))
            frames = list(load_frames(session_dir / "frames.jsonl"))
            events = list(load_events(session_dir / "events.jsonl"))
            summary = json.loads((session_dir / "summary.json").read_text("utf-8"))

            self.assertEqual(metadata["camera"], "x")
            self.assertEqual(len(frames), 1)
            self.assertTrue(frames[0]["observed"])
            self.assertEqual(events[0]["kind"], "mode_change")
            self.assertEqual(summary["frames"], 1)
            self.assertEqual(summary["events"], 1)

    def test_exception_is_recorded_in_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                with SessionRecorder(temp_dir, "session-error"):
                    raise RuntimeError("camera lost")
            except RuntimeError:
                pass
            summary = json.loads(
                (Path(temp_dir) / "session-error" / "summary.json").read_text("utf-8")
            )
            self.assertIn("RuntimeError", summary["exception"])


if __name__ == "__main__":
    unittest.main()
