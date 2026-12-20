"""``behavision-batch``: process a whole folder of videos.

    behavision-batch status  VIDEOS RESULTS              what is done, running, queued, failed
    behavision-batch work    VIDEOS RESULTS --config C   track queued videos (GPU); run one per machine/GPU
    behavision-batch analyze RESULTS --config C          shared calibration + analysis of every tracked video
    behavision-batch report  VIDEOS RESULTS --config C   review pages and annotated videos
    behavision-batch run     VIDEOS RESULTS --config C   work, then analyze, then report (one machine)

Every command can be stopped and run again: finished work is skipped, and
tracking resumes from its last finished chunk.
"""

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from behavision.batch import queue
from behavision.config import load_config


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def status(video_dir: Path, results: Path, verify: bool = False, max_attempts: int = 2) -> list[dict]:
    rows = []
    for video in queue.find_videos(video_dir):
        state = queue.video_state(results / video.id, max_attempts, video=video if verify else None)
        rows.append({"video": video.id, **state})
    return rows


def print_status(rows: list[dict]) -> None:
    counts = Counter(r["state"] for r in rows)
    analyzed = sum(r["state"] == "tracked" and r["analyzed"] for r in rows)
    print(f"{len(rows)} videos: " + ", ".join(f"{counts[s]} {s}" for s in
                                              ("tracked", "running", "queued", "failed", "changed") if counts[s])
          + f" ({analyzed} analyzed)")
    for r in rows:
        if r["state"] == "tracked":
            continue
        progress = f"{r['chunks_done']}/{r['chunks_total'] or '?'} chunks" if r["chunks_done"] else ""
        extra = r.get("worker") or r.get("error") or ""
        print(f"  {r['state']:<8} {r['video']}  {progress}  {extra}".rstrip())


def work(video_dir: Path, results: Path, config: dict, shard=None, max_videos: int | None = None,
         work_dir: Path | None = None, max_attempts: int = 2, worker: str | None = None, tracker=None) -> dict:
    """Track queued videos one after another until none are left (or ``max_videos``)."""
    from behavision.cli import SettingsMismatch, run_tracking

    worker = worker or queue.worker_name()
    done = failed = 0
    tried: set[str] = set()
    log(f"Worker {worker} started" + (f" on shard {shard[0]}/{shard[1]}" if shard else ""))
    while max_videos is None or done + failed < max_videos:
        # Re-scan each time: other workers finish videos and new files arrive.
        pending = [v for v in queue.find_videos(video_dir)
                   if v.id not in tried and queue.in_shard(v.id, shard)
                   and queue.video_state(results / v.id, max_attempts)["state"] == "queued"]
        if not pending:
            break
        video = pending[0]
        tried.add(video.id)
        out = results / video.id
        claim = queue.Claim(out, worker, video)
        if not claim.acquire():
            continue
        try:
            if queue.video_state(out, max_attempts, video=video)["state"] == "changed":
                raise RuntimeError("video file differs from the one tracked before; move the old results away")
            queue.record_fingerprint(out, video)
            if tracker is None:  # load the models once per worker, not once per video
                from behavision.pipeline.inactivity import MouseTracker

                tracker = MouseTracker(config)
            log(f"Tracking {video.id}")
            run_tracking(str(video.path), out, config, work_dir=work_dir / video.id if work_dir else None,
                         tracker=tracker)
            (out / "error.json").unlink(missing_ok=True)
            done += 1
        except KeyboardInterrupt:
            raise
        except Exception as error:  # one bad video must not stop the batch
            attempts = queue.record_error(out, f"{type(error).__name__}: {error}", traceback.format_exc(),
                                          permanent=isinstance(error, SettingsMismatch))
            log(f"FAILED {video.id} (attempt {attempts}): {error}")
            failed += 1
        finally:
            claim.release()
    log(f"Worker {worker} finished: {done} tracked, {failed} failed")
    return {"tracked": done, "failed": failed}


def report(video_dir: Path, results: Path, config: dict, annotated: bool = True, review: bool = True) -> int:
    """Review pages and annotated videos for analyzed videos whose analysis changed since the last report."""
    from behavision.cli import write_analysis, write_reports

    written = 0
    for video in queue.find_videos(video_dir):
        out = results / video.id
        stamp = out / "analysis_stamp.json"
        if not stamp.exists():
            continue
        done_stamp = out / "report_stamp.json"
        wanted = {**json.loads(stamp.read_text()), "review": review, "annotated": annotated}
        if done_stamp.exists() and json.loads(done_stamp.read_text()) == wanted:
            continue
        log(f"Reports for {video.id}")
        result = write_analysis(out, config, video.id, cohort_threshold=wanted["motion_threshold"], write=False)
        write_reports(str(video.path), out, config, video.id, result, review=review, annotated=annotated)
        done_stamp.write_text(json.dumps(wanted) + "\n")
        written += 1
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="behavision-batch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, videos=True, config=True):
        p = sub.add_parser(name)
        if videos:
            p.add_argument("videos", type=Path, help="Folder with videos (searched recursively)")
        p.add_argument("results", type=Path, help="Results folder (one subfolder per video)")
        if config:
            p.add_argument("--config", type=Path, required=True)
        p.add_argument("--max-attempts", type=int, default=2, help="Give up on a video after this many failures")
        return p

    p = add("status", config=False)
    p.add_argument("--verify", action="store_true", help="Also check that video files did not change (reads 2 MB each)")
    p.add_argument("--json", action="store_true")
    for name in ("work", "run"):
        p = add(name)
        p.add_argument("--shard", help="i/n: this worker takes only its share of the videos (for several machines)")
        p.add_argument("--max-videos", type=int, default=None)
        p.add_argument("--work-dir", type=Path, default=None, help="Scratch folder for temporary frames")
        p.add_argument("--worker", default=None, help="Worker name shown in status")
    add("analyze", videos=False)
    for name in ("report", "run"):
        p = sub.choices[name] if name in sub.choices else add(name)
        p.add_argument("--no-annotated", action="store_true", help="Skip annotated.mp4")
        p.add_argument("--no-review", action="store_true", help="Skip the review page")
    args = parser.parse_args(argv)

    if getattr(args, "videos", None) is not None and not args.videos.is_dir():
        parser.error(f"video folder not found: {args.videos}")
    args.results.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config, extra_sections=("open_field",)) if getattr(args, "config", None) else None

    if args.command == "status":
        rows = status(args.videos, args.results, args.verify, args.max_attempts)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print_status(rows)
        return 0
    if args.command in ("work", "run"):
        result = work(args.videos, args.results, config, queue.parse_shard(args.shard), args.max_videos,
                      args.work_dir, args.max_attempts, args.worker)
        if args.command == "work":
            return 1 if result["failed"] else 0
    if args.command in ("analyze", "run"):
        from behavision.aggregate import combine, write_combined
        from behavision.batch.cohort import analyze_cohort

        analyze_cohort(args.results, config, log=log)
        write_combined(args.results, *combine(args.results))
    if args.command in ("report", "run"):
        count = report(args.videos, args.results, config, annotated=not args.no_annotated, review=not args.no_review)
        log(f"Reports written for {count} videos")
    if args.command == "run":
        rows = status(args.videos, args.results, max_attempts=args.max_attempts)
        print_status(rows)
        return 1 if any(r["state"] == "failed" for r in rows) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
