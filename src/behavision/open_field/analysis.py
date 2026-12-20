"""Open-field measures from a tracked body-centre trajectory.

Zones are mutually exclusive and defined as fractions of the arena side, so
they are identical in every video once positions are in arena coordinates:

- corner: a square of ``corner_fraction`` x side in each of the 4 corners
- center: the central square of ``center_fraction`` x side
- periphery: the rest of the floor

A sample is assigned to exactly one zone (corner wins over periphery; center
and corners cannot overlap for center_fraction + 2 * corner_fraction <= 1).
Distance moved between two samples is credited to the zone of the later
sample, as EthoVision does for "distance moved in zone".
"""

import numpy as np
import pandas as pd


ZONES = ("center", "periphery", "corner")
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")

DEFAULTS = {
    "side_cm": 40.0,  # inner floor side; set to the lab's measured value
    "center_fraction": 0.5,  # central square = 50% of the side (25% of the floor area)
    "corner_fraction": 1 / 6,  # corner squares = 1/6 of the side
    "max_gap_s": 1.0,  # untracked gaps up to this long are interpolated
    "smooth_samples": 3,  # centred rolling median against centroid jitter
    "bin_s": 300.0,  # time bins (5 min, as in the EthoVision export)
}


def zone_of(x_cm: np.ndarray, y_cm: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """(zone, corner name or '') for arena positions in cm."""
    s = settings["side_cm"]
    c = settings["corner_fraction"] * s
    half_center = settings["center_fraction"] * s / 2
    x, y = np.clip(x_cm, 0, s), np.clip(y_cm, 0, s)
    left, right, top, bottom = x < c, x > s - c, y < c, y > s - c
    corner = np.full(x.shape, "", dtype=object)
    corner[top & left], corner[top & right] = "top_left", "top_right"
    corner[bottom & right], corner[bottom & left] = "bottom_right", "bottom_left"
    center = (np.abs(x - s / 2) <= half_center) & (np.abs(y - s / 2) <= half_center)
    zone = np.where(corner != "", "corner", np.where(center, "center", "periphery")).astype(object)
    return zone, corner


def clean_track(tracking: pd.DataFrame, arena, fps: float, settings: dict) -> pd.DataFrame:
    """Per-sample positions in cm with gaps filled (short) or marked missing (long), smoothed."""
    t = tracking.sort_values("frame").reset_index(drop=True)
    xs = t["body_x"] if "body_x" in t else t["x"]
    ys = t["body_y"] if "body_y" in t else t["y"]
    ok = t["tracked"].astype(bool) & xs.notna()
    cm = np.full((len(t), 2), np.nan)
    if ok.any():
        cm[ok.to_numpy()] = arena.to_cm(np.c_[xs[ok], ys[ok]])
    pos = pd.DataFrame({"x_cm": cm[:, 0], "y_cm": cm[:, 1]})
    # Fill only whole gaps of at most max_gap samples; longer gaps stay missing.
    max_gap = int(round(settings["max_gap_s"] * fps))
    missing = pos["x_cm"].isna().to_numpy()
    run_id = np.cumsum(np.r_[True, missing[1:] != missing[:-1]])
    run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    fillable = missing & (run_len <= max_gap)
    keep = pd.Series(~missing | fillable, index=pos.index)
    filled = pos.interpolate(limit_area="inside").where(keep, axis=0)
    k = int(settings["smooth_samples"])
    if k > 1:
        filled = filled.rolling(k, center=True, min_periods=1).median().where(filled.notna())
    out = pd.DataFrame({"frame": t["frame"], "time_s": t["time_s"].round(3), "tracked": ok,
                        "x_px": xs.round(2), "y_px": ys.round(2),
                        "x_cm": filled["x_cm"].round(3), "y_cm": filled["y_cm"].round(3)})
    valid = out["x_cm"].notna()
    zone = np.full(len(out), "missing", dtype=object)
    corner = np.full(len(out), "", dtype=object)
    if valid.any():
        z, c = zone_of(out.loc[valid, "x_cm"].to_numpy(), out.loc[valid, "y_cm"].to_numpy(), settings)
        zone[valid.to_numpy()], corner[valid.to_numpy()] = z, c
    out["zone"], out["corner"] = zone, corner
    step = np.hypot(out["x_cm"].diff(), out["y_cm"].diff())
    out["step_cm"] = step.where(valid & valid.shift(fill_value=False), 0.0).fillna(0.0).round(4)
    dt = out["time_s"].diff()
    out["speed_cm_s"] = (out["step_cm"] / dt).round(3)
    return out


def corner_bouts(track: pd.DataFrame, dt: float) -> pd.DataFrame:
    """One row per continuous stay in a corner (any of the four)."""
    rows = []
    corner = track["corner"].to_numpy()
    times = track["time_s"].to_numpy()
    i = 0
    while i < len(corner):
        if corner[i]:
            j = i
            while j + 1 < len(corner) and corner[j + 1] == corner[i]:
                j += 1
            rows.append({"bout": len(rows) + 1, "corner": corner[i], "entry_s": round(float(times[i]), 3),
                         "exit_s": round(float(times[j] + dt), 3), "duration_s": round(float(times[j] - times[i] + dt), 3),
                         "distance_cm": round(float(track["step_cm"].iloc[i + 1:j + 1].sum()), 2)})
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=["bout", "corner", "entry_s", "exit_s", "duration_s", "distance_cm"])


def summarize(track: pd.DataFrame, bouts: pd.DataFrame, dt: float, settings: dict) -> dict:
    valid = track["zone"] != "missing"
    total = float(track["step_cm"].sum())
    out = {
        "duration_s": round(len(track) * dt, 2),
        "tracked_fraction": round(float(track["tracked"].mean()), 4),
        "missing_s": round(float((~valid).sum() * dt), 2),
        "total_distance_cm": round(total, 1),
        "mean_speed_cm_s": round(total / (valid.sum() * dt), 3) if valid.any() else None,
    }
    for z in ZONES:
        inside = track["zone"] == z
        out[f"distance_{z}_cm"] = round(float(track.loc[inside, "step_cm"].sum()), 1)
        out[f"time_{z}_s"] = round(float(inside.sum() * dt), 2)
        out[f"time_{z}_pct"] = round(100 * float(inside.sum() / max(valid.sum(), 1)), 2)
    out["center_entries"] = int(((track["zone"] == "center") & (track["zone"].shift() != "center")
                                 & (track["zone"].shift().notna())).sum())
    out["corner_bouts"] = int(len(bouts))
    out["corner_bout_mean_s"] = round(float(bouts["duration_s"].mean()), 2) if len(bouts) else 0.0
    out["corner_bout_total_s"] = round(float(bouts["duration_s"].sum()), 2) if len(bouts) else 0.0
    for c in CORNERS:
        sel = bouts[bouts["corner"] == c] if len(bouts) else bouts
        out[f"corner_bouts_{c}"] = int(len(sel))
    return out


def time_bins(track: pd.DataFrame, dt: float, bin_s: float) -> pd.DataFrame:
    rows = []
    start = 0.0
    end = float(track["time_s"].iloc[-1]) + dt if len(track) else 0.0
    while start < end - 1e-9:
        sel = track[(track["time_s"] >= start) & (track["time_s"] < start + bin_s)]
        row = {"bin_start_s": start, "bin_end_s": min(start + bin_s, end),
               "distance_cm": round(float(sel["step_cm"].sum()), 1)}
        for z in ZONES:
            inside = sel["zone"] == z
            row[f"distance_{z}_cm"] = round(float(sel.loc[inside, "step_cm"].sum()), 1)
            row[f"time_{z}_s"] = round(float(inside.sum() * dt), 2)
        rows.append(row)
        start += bin_s
    return pd.DataFrame(rows)


def analyze(tracking: pd.DataFrame, arena, fps_tracked: float, settings: dict | None = None) -> dict:
    """``fps_tracked`` is the sampling rate of ``tracking`` (e.g. 10 per s)."""
    settings = {**DEFAULTS, **(settings or {}), "side_cm": arena.side_cm}
    if settings["center_fraction"] + 2 * settings["corner_fraction"] > 1 + 1e-9:
        raise ValueError("center and corner zones overlap; need center_fraction + 2 * corner_fraction <= 1")
    dt = 1.0 / fps_tracked
    track = clean_track(tracking, arena, fps_tracked, settings)
    bouts = corner_bouts(track, dt)
    return {"track": track, "corner_bouts": bouts, "summary": summarize(track, bouts, dt, settings),
            "bins": time_bins(track, dt, settings["bin_s"]), "settings": settings}
