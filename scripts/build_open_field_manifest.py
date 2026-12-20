"""Build the open-field manifest (one row per animal) from the lab drive. Read-only.

    python scripts/build_open_field_manifest.py "<.../ELStrap.Ai14.TSC OF>" OUT.csv

Expects, inside the experiment folder: one folder per cohort ("... CT<n> OF")
with "Media Files/Trial <N>.(avi|mpg)" and "Export Files/Statistics-*.xlsx",
and the cohort sheet "<experiment> Cohorts.xlsx" (sheet "OF") mapping
trial -> Animal#, Sex, Group ID, Subject ID.

Videos much shorter than the session (failed recordings) are listed in
OUT_skipped.csv with their original trial numbers and left out.
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import pandas as pd


def read_cohort_sheet(path: Path, sheet: str = "OF") -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet, header=None).iloc[:, :6]
    rows, cohort, session = [], None, None
    for _, r in raw.iterrows():
        first = str(r[0])
        m = re.search(r"CT(\d+)", first)
        if m and sheet in first:
            cohort, session = f"CT{m.group(1)}", first.strip()
            continue
        if first.strip() == "SN" or pd.isna(r[0]) or pd.isna(r[5]):
            continue
        rows.append({"cohort": cohort, "session": session, "trial": int(r[5]), "animal": str(r[1]).strip(),
                     "sex": str(r[2]).strip(), "group": str(r[3]).strip(), "subject_id": str(r[4]).strip()})
    return pd.DataFrame(rows)


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    info = {"fps": round(fps, 3), "frames": int(frames), "duration_s": round(frames / fps, 1) if fps else 0.0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--min-duration-s", type=float, default=600.0)
    args = parser.parse_args(argv)
    root = args.experiment_dir
    sheet = next(root.glob("*Cohorts.xlsx"))
    animals = read_cohort_sheet(sheet)
    videos = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and re.search(r"CT\d+ OF$", p.name)):
        cohort = re.search(r"CT\d+", folder.name).group(0)
        exports = sorted((folder / "Export Files").glob("Statistics-*.xlsx"))
        for video in sorted((folder / "Media Files").iterdir()):
            m = re.search(r"Trial\s+(\d+)", video.name)
            if not m or video.suffix.lower() not in (".avi", ".mpg", ".mp4", ".mov"):
                continue
            videos.append({"cohort": cohort, "trial": int(m.group(1)), "file": video.name, "video_path": str(video),
                           "ethovision_export": str(exports[0]) if exports else "", **video_info(video)})
    videos = pd.DataFrame(videos)
    merged = videos.merge(animals, on=["cohort", "trial"], how="outer", indicator=True)
    short = merged["duration_s"] < args.min_duration_s
    skipped = merged[short | (merged["_merge"] != "both")].drop(columns="_merge")
    usable = merged[~short & (merged["_merge"] == "both")].drop(columns="_merge")
    cols = ["cohort", "session", "trial", "animal", "sex", "group", "subject_id", "file", "video_path",
            "ethovision_export", "fps", "frames", "duration_s", "width", "height"]
    usable[cols].sort_values(["cohort", "trial"]).to_csv(args.out, index=False)
    skipped.sort_values(["cohort", "trial"]).to_csv(args.out.with_name(args.out.stem + "_skipped.csv"), index=False)
    print(f"{len(usable)} animals with usable videos; {len(skipped)} skipped "
          f"(short recordings or no animal in the cohort sheet) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
