"""``behavision-openfield``: open-field analysis for a list of animals.

    behavision-openfield MANIFEST.csv RESULTS --config configs/open_field.yaml [--only CT1_Trial01 ...]
    behavision-openfield MANIFEST.csv RESULTS --config ... --combine-only

MANIFEST has one row per animal: cohort, trial, video_path, animal, sex,
group, subject_id (extra columns are carried into the spreadsheet). Each
animal gets ``RESULTS/<cohort>/<cohort>_Trial<NN>_<animal>/``; finished steps are
skipped on a rerun and tracking resumes from its last chunk. Videos are only
read, never written.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from behavision.config import load_config
from behavision.open_field import analysis, report
from behavision.open_field.arena import Arena, background, find_arena


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def animal_name(row) -> str:
    return f"{row['cohort']}_Trial{int(row['trial']):02d}_{row['animal']}"


def load_settings(config_path: Path) -> tuple[dict, dict]:
    """(pipeline config for tracking, open-field settings)."""
    config = load_config(config_path, extra_sections=("open_field",))
    return config, {**analysis.DEFAULTS, **config.pop("open_field", {})}


def get_arena(video: str, out: Path, of: dict) -> Arena:
    path = out / "arena.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("side_cm") != of["side_cm"]:
            # Corners are in pixels and stay valid; only the cm scale changes.
            saved["side_cm"] = of["side_cm"]
            path.write_text(json.dumps(saved, indent=2, default=float) + "\n")
        return Arena(np.array(saved["corners_px"], float), of["side_cm"], saved.get("method", "auto"))
    bg = background(video)
    cv2.imwrite(str(out / "background.png"), bg)
    arena, diagnostics = find_arena(bg, of["side_cm"])
    path.write_text(json.dumps({**arena.to_dict(), "diagnostics": diagnostics}, indent=2, default=float) + "\n")
    return arena


def process(row, results: Path, config: dict, of: dict, tracker=None, annotated: bool = True) -> dict:
    from behavision.cli import run_tracking

    name = animal_name(row)
    out = results / row["cohort"] / name
    out.mkdir(parents=True, exist_ok=True)
    video = str(row["video_path"])
    if not (out / "tracking.csv").exists():
        log(f"{name}: tracking")
        run_tracking(video, out, config, tracker=tracker)
    meta = json.loads((out / "video_meta.json").read_text())
    tracking = pd.read_csv(out / "tracking.csv")
    step = max(1, round(meta["fps"] / config["tracking"]["target_fps"])) if config["tracking"].get("target_fps") else 1
    fps_tracked = meta["fps"] / step

    arena = get_arena(video, out, of)
    bg = cv2.imread(str(out / "background.png")) if (out / "background.png").exists() else background(video)
    result = analysis.analyze(tracking, arena, fps_tracked, of)
    info = {k: row[k] for k in row.index
            if k not in ("video_path", "ethovision_export", "fps", "frames", "duration_s", "width", "height")}
    result["track"].to_csv(out / "positions.csv", index=False)
    result["corner_bouts"].to_csv(out / "corner_bouts.csv", index=False)
    result["bins"].to_csv(out / "time_bins.csv", index=False)
    summary = {"name": name, **info, "video": video, "video_fps": meta["fps"], "tracked_fps": round(fps_tracked, 3),
               **result["summary"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    report.arena_check_image(bg, arena, result["settings"], out / "arena_zones.png", name)
    title = f"{name}  ({row['group']}, {row['subject_id']})"
    report.trajectory_figure(bg, result["track"], arena, result["settings"], title, out / "trajectory.png")
    report.raster_figure({name: result["track"]}, out / "zone_raster.png", title)
    if annotated and not (out / "annotated.mp4").exists():
        log(f"{name}: annotated video")
        report.annotated_video(video, result["track"], arena, result["settings"], out / "annotated.mp4", name)
    log(f"{name}: {summary['total_distance_cm']:.0f} cm; center {summary['time_center_s']:.0f} s, "
        f"periphery {summary['time_periphery_s']:.0f} s, corners {summary['time_corner_s']:.0f} s "
        f"in {summary['corner_bouts']} bouts; tracked {summary['tracked_fraction']:.1%}")
    return summary


def read_ethovision(path: Path) -> pd.DataFrame:
    """EthoVision statistics export -> trial, bin, zone, distance_cm."""
    raw = pd.read_excel(path, header=None)
    rows = []
    for _, r in raw.iloc[4:].iterrows():
        if pd.isna(r[0]) or pd.isna(r[3]):
            continue
        rows.append({"trial": int(str(r[0]).split()[-1]), "bin": str(r[1]), "zone": str(r[2]).strip(),
                     "distance_cm": float(r[3])})
    return pd.DataFrame(rows)


def ethovision_comparison(summaries: pd.DataFrame, results: Path, ethovision: dict[str, Path],
                          side_cm: float = 40.0) -> pd.DataFrame:
    rows = []
    for cohort, path in ethovision.items():
        ev = read_ethovision(path)
        totals = ev.groupby(["trial", "zone"])["distance_cm"].sum().unstack()
        for _, s in summaries[summaries["cohort"] == cohort].iterrows():
            trial = int(s["trial"])
            if trial not in totals.index:
                continue
            bins = pd.read_csv(results / cohort / s["name"] / "time_bins.csv")
            ev_bins = ev[(ev["trial"] == trial) & (ev["zone"] == "In Total")]["distance_cm"].tolist()
            rows.append({"name": s["name"], "cohort": cohort, "trial": trial, "animal": s["animal"],
                         "ethovision_total_cm": round(float(totals.loc[trial].get("In Total", np.nan)), 1),
                         "ours_total_cm": s["total_distance_cm"],
                         "ethovision_center_cm": round(float(totals.loc[trial].get("In Center", np.nan)), 1),
                         "ours_center_cm": s["distance_center_cm"],
                         "ethovision_bins_cm": "; ".join(f"{v:.0f}" for v in ev_bins),
                         "ours_bins_cm": "; ".join(f"{v:.0f}" for v in bins["distance_cm"])})
    out = pd.DataFrame(rows)
    if len(out):
        out["total_ratio_ours_over_ev"] = (out["ours_total_cm"] / out["ethovision_total_cm"]).round(3)
        # Arena side that would make our total distance equal EthoVision's. If it is
        # the same for every animal, it estimates the real arena size.
        out["arena_side_cm_implied_by_ev"] = (side_cm / out["total_ratio_ours_over_ev"]).round(1)
    return out


def combine(manifest: pd.DataFrame, results: Path, of: dict, ethovision: dict[str, Path], out_name: str) -> Path:
    summaries, bouts, bins, tracks = [], [], [], {}
    for _, row in manifest.iterrows():
        d = results / row["cohort"] / animal_name(row)
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        summaries.append(s)
        b = pd.read_csv(d / "corner_bouts.csv")
        b.insert(0, "name", s["name"])
        for k in ("cohort", "trial", "animal", "subject_id", "group", "sex"):
            b.insert(1, k, row[k])
        bouts.append(b)
        t = pd.read_csv(d / "time_bins.csv")
        t.insert(0, "name", s["name"])
        bins.append(t)
        tracks.setdefault(row["cohort"], {})[s["name"]] = pd.read_csv(d / "positions.csv", usecols=["time_s", "zone"])
    if not summaries:
        raise RuntimeError("No finished animals to combine")
    summary = pd.DataFrame(summaries)
    first = ["name", "cohort", "session", "trial", "animal", "subject_id", "sex", "group"]
    summary = summary[[c for c in first if c in summary] + [c for c in summary if c not in first]]
    settings = pd.DataFrame([
        ("Arena", f"inner floor, found automatically per video; side = {of['side_cm']} cm (to be confirmed by the lab)"),
        ("Center zone", f"central square, {of['center_fraction']:.0%} of the side"),
        ("Corner zones", f"4 squares, {of['corner_fraction']:.3f} of the side each ({of['corner_fraction'] * of['side_cm']:.1f} cm)"),
        ("Periphery", "rest of the floor; zones are mutually exclusive"),
        ("Position", "body centre (tail removed) from Grounding DINO + SAM2 segmentation"),
        ("Sampling", "10 positions per second for every cohort"),
        ("Smoothing", f"centred rolling median of {of['smooth_samples']} samples; gaps up to {of['max_gap_s']} s interpolated"),
        ("Distance in zone", "step length credited to the zone of the later sample"),
    ], columns=["setting", "value"])
    comparison = ethovision_comparison(summary, results, ethovision, of["side_cm"])
    (results / "README.txt").write_text(README)
    path = results / out_name
    with pd.ExcelWriter(path) as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        (pd.concat(bouts) if bouts else pd.DataFrame()).to_excel(writer, sheet_name="Corner bouts", index=False)
        (pd.concat(bins) if bins else pd.DataFrame()).to_excel(writer, sheet_name="5-min bins", index=False)
        comparison.to_excel(writer, sheet_name="EthoVision comparison", index=False)
        settings.to_excel(writer, sheet_name="Settings", index=False)
    for cohort, cohort_tracks in tracks.items():
        report.raster_figure(cohort_tracks, results / cohort / f"{cohort}_zone_raster.png", f"{cohort}: zone over time")
    log(f"Spreadsheet: {path} ({len(summary)} animals)")
    return path


README = """Open-field results (Behavision)

One folder per animal: <cohort>/<cohort>_Trial<NN>_<animal>/  (trial numbers as in the original videos)
  positions.csv      every sample (10 per second): time_s, x/y in pixels and cm, zone, corner, step and speed
  corner_bouts.csv   each stay in a corner: corner, entry_s, exit_s, duration_s, distance_cm
  time_bins.csv      distance and time per zone in 5-minute bins
  summary.json       all totals for the animal
  trajectory.png     path on the video and in arena coordinates, zones shaded
  zone_raster.png    zone over time
  annotated.mp4      the video with zones, body-centre trail and current zone
  arena_zones.png    the detected arena floor and zones on the background (check these)
  arena.json         arena corners in pixels; tracking.csv raw tracking output
<cohort>/<cohort>_zone_raster.png   zone over time, all animals of the cohort

Spreadsheet sheets: Summary (one row per animal), Corner bouts, 5-min bins,
EthoVision comparison, Settings (zone definitions and parameters).

Zones are mutually exclusive: corner (4 squares) > center (central square) > periphery (rest).
Distances are in cm assuming the arena side in Settings; if the real size differs,
all distances scale by (real side / assumed side). Times and bouts do not change.
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="Names like CT1_Trial01 (prefix match)")
    parser.add_argument("--shard", help="i/n: process only this share of the animals (one per Colab session)")
    parser.add_argument("--combine-only", action="store_true")
    parser.add_argument("--no-annotated", action="store_true")
    parser.add_argument("--spreadsheet", default="OpenField_results.xlsx")
    args = parser.parse_args(argv)
    config, of = load_settings(args.config)
    manifest = pd.read_csv(args.manifest)
    ethovision = {c: Path(p) for c, p in manifest.groupby("cohort")["ethovision_export"].first().dropna().items()} \
        if "ethovision_export" in manifest else {}
    if args.only:
        manifest = manifest[manifest.apply(lambda r: any(animal_name(r).startswith(o) for o in args.only), axis=1)]
    if args.shard:
        from behavision.batch.queue import in_shard, parse_shard

        shard = parse_shard(args.shard)
        manifest = manifest[manifest.apply(lambda r: in_shard(animal_name(r), shard), axis=1)]
        log(f"Shard {args.shard}: {len(manifest)} animals")
    args.results.mkdir(parents=True, exist_ok=True)
    failed = []
    if not args.combine_only:
        tracker = None
        for _, row in manifest.iterrows():
            try:
                if tracker is None and not (args.results / row["cohort"] / animal_name(row) / "tracking.csv").exists():
                    from behavision.pipeline.inactivity import MouseTracker

                    tracker = MouseTracker(config)
                process(row, args.results, config, of, tracker, annotated=not args.no_annotated)
            except Exception as error:  # keep going; report at the end
                failed.append(animal_name(row))
                log(f"FAILED {animal_name(row)}: {error}\n{traceback.format_exc()}")
    combine(manifest, args.results, of, ethovision, args.spreadsheet)
    if failed:
        log("Failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
