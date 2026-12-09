"""Cohort calibration: one definition of "still" for every video of a cohort.

A cohort is one results folder analyzed with one config (same rig, camera and
animal type). Each video alone can mislead the automatic threshold: a mouse
that is almost never still has no clear still mode, and Otsu then splits its
movement instead. Pooling the motion of all videos gives a threshold set by
the still periods that do exist across the cohort, and makes inactive time
comparable between animals.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from behavision.behavior.activity import otsu_threshold, video_motion


# A video whose own threshold is this far from the cohort's is reported.
OUTLIER_RATIO = 2.0
# Frames used per video when pooling, so long videos do not outweigh short ones.
FRAMES_PER_VIDEO = 20000


def tracked_runs(results: Path) -> list[Path]:
    return sorted(p for p in Path(results).iterdir()
                  if p.is_dir() and (p / "tracking.csv").exists() and (p / "video_meta.json").exists())


def cohort_threshold(runs: list[Path], config: dict, seed: int = 0) -> dict:
    """Pooled Otsu threshold over all videos, plus each video's own threshold for comparison."""
    bounds = config["activity"]["motion_threshold_bounds"]
    rng = np.random.default_rng(seed)
    pooled, per_video = [], {}
    for run in runs:
        m = video_motion(pd.read_csv(run / "tracking.csv"), config)
        values = m["motion"][~m["uncertain"]].dropna().to_numpy()
        if values.size == 0:
            continue
        per_video[run.name] = round(otsu_threshold(values, bounds), 5)
        if values.size > FRAMES_PER_VIDEO:
            values = rng.choice(values, FRAMES_PER_VIDEO, replace=False)
        pooled.append(values)
    if not pooled:
        raise ValueError("No tracked videos to calibrate on")
    threshold = otsu_threshold(np.concatenate(pooled), bounds)
    outliers = {name: own for name, own in per_video.items()
                if own > threshold * OUTLIER_RATIO or own < threshold / OUTLIER_RATIO}
    return {"motion_threshold": round(threshold, 5), "method": "otsu on pooled motion",
            "videos": len(per_video), "frames_per_video_max": FRAMES_PER_VIDEO,
            "per_video_threshold": per_video, "outliers": outliers,
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def analyze_cohort(results: Path, config: dict, log=print) -> dict:
    """Calibrate on all tracked videos, then re-analyze each one with the shared threshold."""
    from behavision.cli import write_analysis

    runs = tracked_runs(results)
    cohort = cohort_threshold(runs, config)
    (Path(results) / "cohort.json").write_text(json.dumps(cohort, indent=2) + "\n")
    log(f"Cohort threshold {cohort['motion_threshold']} from {cohort['videos']} videos")
    for name, own in cohort["outliers"].items():
        log(f"Note: {name} alone would use {own} ({own / cohort['motion_threshold']:.1f}x the cohort threshold)")
    for run in runs:
        write_analysis(run, config, run.name, cohort_threshold=cohort["motion_threshold"])
        (run / "analysis_stamp.json").write_text(json.dumps(
            {"motion_threshold": cohort["motion_threshold"], "computed_utc": cohort["computed_utc"]}) + "\n")
    return cohort
