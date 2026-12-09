import json
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from behavision.batch import cohort, queue
from behavision.batch.cli import main as batch_main, report, status, work
from behavision.config import load_config
from behavision.pipeline.inactivity import MouseTracker
from tests.test_inactivity import FakeDetector, FakeSegmenter, write_video


def quiet(_):
    pass


def fake_tracker(config):
    return MouseTracker(config, detector=FakeDetector(), segmenter=FakeSegmenter())


def config_for_tests():
    config = load_config(None)
    config["tracking"]["chunk_size"] = 10
    return config


class QueueTests(unittest.TestCase):
    def test_find_videos_recursive_and_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a").mkdir()
            (tmp / "a" / "m1.avi").write_bytes(b"x")
            (tmp / "m2.MP4").write_bytes(b"x")
            (tmp / "notes.txt").write_text("x")
            self.assertEqual([v.id for v in queue.find_videos(tmp)], ["m1", "m2"])
            (tmp / "m1.mp4").write_bytes(b"y")
            with self.assertRaises(ValueError):
                queue.find_videos(tmp)

    def test_shards_split_videos_exactly_once(self):
        ids = [f"video{i}" for i in range(50)]
        taken = [sum(queue.in_shard(v, (i, 3)) for i in range(3)) for v in ids]
        self.assertEqual(set(taken), {1})
        self.assertEqual(queue.parse_shard("2/4"), (2, 4))
        with self.assertRaises(ValueError):
            queue.parse_shard("4/4")

    def test_states_from_folder_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(queue.video_state(out)["state"], "queued")
            (out / "claim.json").write_text(json.dumps({"worker": "w", "heartbeat": time.time()}))
            self.assertEqual(queue.video_state(out)["state"], "running")
            (out / "claim.json").write_text(json.dumps({"worker": "w", "heartbeat": time.time() - 3600}))
            self.assertEqual(queue.video_state(out)["state"], "queued")  # stale claim: worker died
            queue.record_error(out, "boom")
            self.assertEqual(queue.video_state(out, max_attempts=2)["state"], "queued")
            queue.record_error(out, "boom")
            self.assertEqual(queue.video_state(out, max_attempts=2)["state"], "failed")
            (out / "tracking.csv").write_text("frame\n")
            self.assertEqual(queue.video_state(out)["state"], "tracked")

    def test_changed_video_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video = queue.Video("m", tmp / "m.avi")
            video.path.write_bytes(b"a" * 100)
            (tmp / "out").mkdir()
            queue.record_fingerprint(tmp / "out", video)
            self.assertNotEqual(queue.video_state(tmp / "out", video=video)["state"], "changed")
            video.path.write_bytes(b"b" * 100)
            self.assertEqual(queue.video_state(tmp / "out", video=video)["state"], "changed")

    def test_claim_blocks_other_workers_until_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, video = Path(tmp), queue.Video("m", Path(tmp) / "m.avi")
            first = queue.Claim(out, "w1", video)
            self.assertTrue(first.acquire(settle_s=0))
            self.assertFalse(queue.Claim(out, "w2", video).acquire(settle_s=0))
            first.release()
            self.assertFalse((out / "claim.json").exists())
            self.assertTrue(queue.Claim(out, "w2", video).acquire(settle_s=0))


class BatchTests(unittest.TestCase):
    def make_videos(self, folder: Path):
        folder.mkdir()
        # m1 moves then rests; m2 keeps moving; m3 is not a real video and must fail
        write_video(folder / "m1.avi", [5 + 2 * i for i in range(10)] + [25] * 30)
        write_video(folder / "m2.avi", [5 + (i % 20) for i in range(40)])
        (folder / "m3.avi").write_bytes(b"not a video")

    def test_work_analyze_report_and_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            videos, results = tmp / "videos", tmp / "results"
            self.make_videos(videos)
            results.mkdir()
            config = config_for_tests()
            tracker = fake_tracker(config)

            first = work(videos, results, config, work_dir=tmp / "work", tracker=tracker, max_attempts=2)
            self.assertEqual(first, {"tracked": 2, "failed": 1})
            states = {r["video"]: r["state"] for r in status(videos, results)}
            self.assertEqual(states, {"m1": "tracked", "m2": "tracked", "m3": "queued"})
            self.assertEqual(json.loads((results / "m3" / "error.json").read_text())["attempts"], 1)

            # Second pass retries only the failure, then gives up on it.
            second = work(videos, results, config, work_dir=tmp / "work", tracker=tracker, max_attempts=2)
            self.assertEqual(second, {"tracked": 0, "failed": 1})
            self.assertEqual({r["video"]: r["state"] for r in status(videos, results)}["m3"], "failed")
            self.assertEqual(work(videos, results, config, tracker=tracker), {"tracked": 0, "failed": 0})

            c = cohort.analyze_cohort(results, config, log=quiet)
            self.assertEqual(c["videos"], 2)
            for name in ("m1", "m2"):
                summary = json.loads((results / name / "summary.json").read_text())
                self.assertEqual(summary["calibration"]["motion_threshold_source"], "cohort")
                self.assertEqual(summary["calibration"]["motion_threshold"], c["motion_threshold"])
            self.assertGreater(len(pd.read_csv(results / "m1" / "inactive_bouts.csv")), 0)

            self.assertEqual(report(videos, results, config, annotated=True), 2)
            self.assertTrue((results / "m1" / "annotated.mp4").exists())
            self.assertEqual(report(videos, results, config, annotated=True), 0)  # nothing changed

    def test_new_video_joins_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            videos, results = tmp / "videos", tmp / "results"
            videos.mkdir()
            results.mkdir()
            config = config_for_tests()
            tracker = fake_tracker(config)
            write_video(videos / "a.avi", [5 + 2 * i for i in range(10)] + [25] * 30)
            work(videos, results, config, tracker=tracker)
            self.assertEqual(cohort.analyze_cohort(results, config, log=quiet)["videos"], 1)
            write_video(videos / "b.avi", [5 + (i % 20) for i in range(40)])
            self.assertEqual(work(videos, results, config, tracker=tracker), {"tracked": 1, "failed": 0})
            self.assertEqual(cohort.analyze_cohort(results, config, log=quiet)["videos"], 2)

    def test_status_command_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "v").mkdir()
            write_video(tmp / "v" / "a.avi", [5] * 5)
            self.assertEqual(batch_main(["status", str(tmp / "v"), str(tmp / "r")]), 0)


if __name__ == "__main__":
    unittest.main()
