"""Find videos, decide what each one still needs, and claim work safely.

State of one video, read from ``RESULTS/<id>/``:

- ``tracked``: ``tracking.csv`` exists (the GPU step is done).
- ``running``: ``claim.json`` was refreshed recently by a live worker.
- ``failed``: ``error.json`` records ``max_attempts`` failed attempts.
- ``changed``: the video file differs from the one that was tracked.
- ``queued``: anything else (new, partly tracked, or abandoned by a worker).

Workers on different machines are kept apart in two ways: ``--shard i/n``
splits the videos deterministically (use it whenever several machines share a
folder, e.g. several Colab sessions on one Drive), and claim files stop two
workers on the same file system from picking the same video.
"""

import hashlib
import json
import os
import socket
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path


VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")
STALE_CLAIM_S = 30 * 60
HEARTBEAT_S = 60


@dataclass(frozen=True)
class Video:
    id: str
    path: Path


def find_videos(video_dir: Path) -> list[Video]:
    """Every video under ``video_dir`` (recursive), keyed by file stem."""
    paths = sorted(p for p in Path(video_dir).rglob("*")
                   if p.suffix.lower() in VIDEO_EXTENSIONS and p.is_file() and not p.name.startswith("."))
    by_id: dict[str, list[Path]] = {}
    for p in paths:
        by_id.setdefault(p.stem, []).append(p)
    duplicates = {k: v for k, v in by_id.items() if len(v) > 1}
    if duplicates:
        listing = "; ".join(f"{k}: {', '.join(str(p) for p in v)}" for k, v in duplicates.items())
        raise ValueError(f"Several videos share a name, so their results would collide: {listing}")
    return [Video(k, v[0]) for k, v in by_id.items()]


def fingerprint(path: Path, block: int = 1 << 20) -> str:
    """Cheap identity of a video file: size plus hashes of its first and last MB."""
    size = path.stat().st_size
    digest = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        digest.update(f.read(block))
        if size > block:
            f.seek(max(block, size - block))
            digest.update(f.read(block))
    return f"{size}-{digest.hexdigest()[:16]}"


def in_shard(video_id: str, shard: tuple[int, int] | None) -> bool:
    if shard is None:
        return True
    index, count = shard
    return zlib.crc32(video_id.encode()) % count == index


def parse_shard(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    index, count = (int(x) for x in text.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard must be i/n with 0 <= i < n, got {text}")
    return index, count


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def video_state(out: Path, max_attempts: int = 2, now: float | None = None, video: Video | None = None) -> dict:
    """What one video's result folder says about it."""
    now = time.time() if now is None else now
    meta = _read_json(out / "video_meta.json") or {}
    done_chunks = len(list((out / "tracking_chunks").glob("chunk_*.json"))) if (out / "tracking_chunks").is_dir() else 0
    settings = _read_json(out / "tracking_settings.json") or {}
    chunk_size = settings.get("tracking", {}).get("chunk_size")
    total = -(-meta["frame_count"] // chunk_size) if meta.get("frame_count") and chunk_size else None
    state = {"chunks_done": done_chunks, "chunks_total": total, "analyzed": (out / "analysis_stamp.json").exists()}
    recorded = _read_json(out / "fingerprint.json")
    if video is not None and recorded and recorded.get("fingerprint") != fingerprint(video.path):
        return {**state, "state": "changed"}
    if (out / "tracking.csv").exists():
        return {**state, "state": "tracked"}
    claim = _read_json(out / "claim.json")
    if claim and now - claim.get("heartbeat", 0) < STALE_CLAIM_S:
        return {**state, "state": "running", "worker": claim.get("worker")}
    error = _read_json(out / "error.json")
    if error and (error.get("permanent") or error.get("attempts", 0) >= max_attempts):
        return {**state, "state": "failed", "error": error.get("message")}
    return {**state, "state": "queued", "attempts": (error or {}).get("attempts", 0)}


def worker_name() -> str:
    task = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SLURM_JOB_ID")
    return f"{socket.gethostname()}-{os.getpid()}" + (f"-slurm{task}" if task else "")


class Claim:
    """Hold a video while working on it; a background thread keeps the claim fresh."""

    def __init__(self, out: Path, worker: str, video: Video):
        self.path = out / "claim.json"
        self.worker = worker
        self.video = video
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def acquire(self, settle_s: float = 2.0) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = _read_json(self.path)
        if existing and time.time() - existing.get("heartbeat", 0) < STALE_CLAIM_S and existing.get("worker") != self.worker:
            return False
        self._write()
        time.sleep(settle_s)  # another worker may have written at the same moment; last writer wins
        if (_read_json(self.path) or {}).get("worker") != self.worker:
            return False
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return True

    def _write(self) -> None:
        now = time.time()
        _write_json(self.path, {"worker": self.worker, "video": str(self.video.path), "heartbeat": now,
                                "heartbeat_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))})

    def _beat(self) -> None:
        while not self._stop.wait(HEARTBEAT_S):
            self._write()

    def release(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        if (_read_json(self.path) or {}).get("worker") == self.worker:
            self.path.unlink(missing_ok=True)


def record_fingerprint(out: Path, video: Video) -> None:
    if not (out / "fingerprint.json").exists():
        _write_json(out / "fingerprint.json", {"video": str(video.path), "fingerprint": fingerprint(video.path)})


def record_error(out: Path, message: str, detail: str = "", permanent: bool = False) -> int:
    """Count a failed attempt; ``permanent`` marks errors that retrying cannot fix."""
    previous = _read_json(out / "error.json") or {}
    attempts = previous.get("attempts", 0) + 1
    _write_json(out / "error.json", {"attempts": attempts, "permanent": permanent, "message": message,
                                     "detail": detail[-4000:],
                                     "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return attempts
