"""Open-field figures and annotated video."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from behavision.video.reader import VideoReader  # noqa: E402
from behavision.visualization.activity_report import H264Writer  # noqa: E402


# Zone colours (light/dark-safe, colour-blind-distinguishable): center, periphery, corner.
ZONE_HEX = {"center": "#E8C547", "periphery": "#4C8DBF", "corner": "#D9653B", "missing": "#BBBBBB"}
ZONE_BGR = {k: tuple(int(v[i:i + 2], 16) for i in (5, 3, 1)) for k, v in ZONE_HEX.items()}


def zone_polygons_cm(settings: dict) -> dict:
    s = settings["side_cm"]
    c = settings["corner_fraction"] * s
    h = settings["center_fraction"] * s / 2
    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)  # noqa: E731
    return {"arena": sq(0, 0, s, s), "center": sq(s / 2 - h, s / 2 - h, s / 2 + h, s / 2 + h),
            "top_left": sq(0, 0, c, c), "top_right": sq(s - c, 0, s, c),
            "bottom_right": sq(s - c, s - c, s, s), "bottom_left": sq(0, s - c, c, s)}


def draw_zones(image: np.ndarray, arena, settings: dict, alpha: float = 0.28) -> np.ndarray:
    """Zones drawn in pixel space (follows camera perspective)."""
    out = image.copy()
    overlay = image.copy()
    polys = {k: arena.to_px(v).astype(np.int32) for k, v in zone_polygons_cm(settings).items()}
    cv2.fillPoly(overlay, [polys["center"]], ZONE_BGR["center"])
    for k in ("top_left", "top_right", "bottom_right", "bottom_left"):
        cv2.fillPoly(overlay, [polys[k]], ZONE_BGR["corner"])
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    thick = max(1, image.shape[1] // 640)
    cv2.polylines(out, [polys["arena"]], True, (40, 40, 40), thick, cv2.LINE_AA)
    for k, p in polys.items():
        if k != "arena":
            cv2.polylines(out, [p], True, ZONE_BGR["corner" if k != "center" else "center"], thick, cv2.LINE_AA)
    return out


def trajectory_figure(bg: np.ndarray, track: pd.DataFrame, arena, settings: dict, title: str, path: Path) -> None:
    """Two panels: path on the video background, and path in arena cm with zones."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    img = draw_zones(bg, arena, settings, alpha=0.18)
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ok = track["tracked"]
    axes[0].plot(track.loc[ok, "x_px"], track.loc[ok, "y_px"], color="#1F1F1F", lw=0.5, alpha=0.8)
    pad = 0.08 * (arena.corners[:, 0].max() - arena.corners[:, 0].min())
    axes[0].set_xlim(arena.corners[:, 0].min() - pad, arena.corners[:, 0].max() + pad)
    axes[0].set_ylim(arena.corners[:, 1].max() + pad, arena.corners[:, 1].min() - pad)
    axes[0].set_title("Body-centre path on the video", fontsize=10)
    axes[0].axis("off")

    ax = axes[1]
    s = settings["side_cm"]
    for name, poly in zone_polygons_cm(settings).items():
        if name == "arena":
            ax.add_patch(plt.Polygon(poly, fill=False, ec="#333333", lw=1.2))
        else:
            zone = "center" if name == "center" else "corner"
            ax.add_patch(plt.Polygon(poly, fc=ZONE_HEX[zone], alpha=0.25, ec=ZONE_HEX[zone], lw=1))
    ax.plot(track["x_cm"], track["y_cm"], color="#1F1F1F", lw=0.5, alpha=0.85)
    ax.set_xlim(-1, s + 1)
    ax.set_ylim(s + 1, -1)
    ax.set_aspect("equal")
    ax.set_xlabel("cm")
    ax.set_ylabel("cm")
    ax.set_title("Path in arena coordinates (zones shaded)", fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def raster_figure(tracks: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    """One row per animal; colour = zone at each moment (center / periphery / corner)."""
    names = list(tracks)
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(names) + 1.2))
    for row, name in enumerate(names):
        t = tracks[name]
        dt = float(np.median(np.diff(t["time_s"]))) if len(t) > 1 else 0.1
        zone = t["zone"].to_numpy()
        start = 0
        for i in range(1, len(zone) + 1):
            if i == len(zone) or zone[i] != zone[start]:
                ax.broken_barh([(t["time_s"].iloc[start] / 60, (i - start) * dt / 60)], (row - 0.4, 0.8),
                               facecolors=ZONE_HEX[zone[start]], linewidth=0)
                start = i
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Time (min)")
    ax.set_xlim(0, max(float(t["time_s"].iloc[-1]) for t in tracks.values()) / 60)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ZONE_HEX[z]) for z in ("center", "periphery", "corner")]
    ax.legend(handles, ["Center", "Periphery", "Corner"], ncol=3, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9, borderaxespad=0.2)
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def annotated_video(video_path: str, track: pd.DataFrame, arena, settings: dict, path: Path, title: str,
                    trail_s: float = 3.0) -> None:
    """Video at the tracked rate: zones, body-centre trail, current zone and time."""
    reader = VideoReader(video_path)
    rows = {int(r["frame"]): r for r in track.to_dict("records")}
    frames = sorted(rows)
    fps_out = 1.0 / float(np.median(np.diff(track["time_s"]))) if len(track) > 1 else reader.fps
    scale = max(1, reader.width // 640)
    writer = H264Writer(path, reader.width, reader.height, round(fps_out, 3))
    trail: list[tuple[int, int]] = []
    trail_len = int(trail_s * fps_out)
    wanted = set(frames)
    try:
        while True:
            frame = reader.read_frame()
            if frame is None or frame.index > frames[-1]:
                break
            if frame.index not in wanted:
                continue
            row = rows[frame.index]
            image = draw_zones(frame.image, arena, settings, alpha=0.22)
            if row["tracked"] and np.isfinite(row["x_px"]):
                trail.append((int(row["x_px"]), int(row["y_px"])))
            trail = trail[-trail_len:]
            if len(trail) > 1:
                cv2.polylines(image, [np.array(trail, np.int32)], False, (30, 30, 30), scale, cv2.LINE_AA)
            zone = row["zone"]
            if trail and row["tracked"]:
                cv2.circle(image, trail[-1], 4 * scale, ZONE_BGR[zone], -1, cv2.LINE_AA)
                cv2.circle(image, trail[-1], 4 * scale, (0, 0, 0), 1, cv2.LINE_AA)
            minutes, seconds = divmod(row["time_s"], 60)
            label = f"{title}  {int(minutes):02d}:{seconds:04.1f}  {zone.upper()}" + \
                (f" ({row['corner'].replace('_', ' ')})" if row["corner"] else "")
            size = 0.55 * scale
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
            chip = th + 6
            cv2.rectangle(image, (8, 8), (24 + chip + tw, 16 + th + 6), (255, 255, 255), -1)
            cv2.rectangle(image, (12, 11), (12 + chip, 11 + chip), ZONE_BGR[zone], -1)
            cv2.putText(image, label, (20 + chip, 12 + th), cv2.FONT_HERSHEY_SIMPLEX, size, (30, 30, 30), 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.close()
        reader.release()


def arena_check_image(bg: np.ndarray, arena, settings: dict, path: Path, label: str) -> None:
    image = draw_zones(bg, arena, settings, alpha=0.3)
    for x, y in arena.corners:
        cv2.circle(image, (int(x), int(y)), 5, (0, 0, 255), -1)
    cv2.putText(image, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * max(1, bg.shape[1] // 640), (0, 0, 255), 2)
    cv2.imwrite(str(path), image)
