"""Find the open-field arena floor in a video and map pixels to centimetres.

The floor is a bright, flat square; where it meets the walls there is a thin
dark seam. We (1) take a mouse-free background as the median of frames
spread over the video, (2) find the largest flat bright square-ish region as a
rough floor, (3) on each side, locate the seam line near the rough edge and fit
a straight line through it, and (4) intersect the four lines for the corners.
A homography from those corners to an ``side_cm`` x ``side_cm`` square then
turns any pixel into arena centimetres, which removes the effect of camera
zoom, position and slight tilt, so zones are identical across cohorts.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Arena:
    corners: np.ndarray  # 4x2 pixel corners: top-left, top-right, bottom-right, bottom-left
    side_cm: float
    method: str = "auto"

    @property
    def homography(self) -> np.ndarray:
        s = self.side_cm
        target = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32)
        return cv2.getPerspectiveTransform(self.corners.astype(np.float32), target)

    def to_cm(self, xy: np.ndarray) -> np.ndarray:
        """Pixel (N, 2) -> arena cm (N, 2); origin top-left corner, x right, y down."""
        xy = np.asarray(xy, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(xy, self.homography).reshape(-1, 2)

    def to_px(self, cm: np.ndarray) -> np.ndarray:
        cm = np.asarray(cm, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(cm, np.linalg.inv(self.homography)).reshape(-1, 2)

    def to_dict(self) -> dict:
        return {"corners_px": np.round(self.corners, 1).tolist(), "side_cm": self.side_cm, "method": self.method}


def background(video_path: str, samples: int = 40) -> np.ndarray:
    """Median of frames spread over the video: the arena without the mouse."""
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(n - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _rough_floor(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x1, y1, x2, y2) of the largest flat, bright, square-ish region."""
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat = ((np.hypot(gx, gy) < 6) & (gray > np.percentile(gray, 60))).astype(np.uint8)
    k = int(5 * w / 640) | 1
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat)
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.03 * h * w:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        score = area * aspect ** 4 * (area / (bw * bh)) ** 2
        if score > best_score:
            best, best_score = (x, y, x + bw, y + bh), score
    if best is None:
        raise RuntimeError("No arena floor found")
    return best


def _fit_side(seam: np.ndarray, side: str, box, band: float) -> tuple[np.ndarray, float]:
    """Fit the seam line on one side; returns (point, direction) form and the fraction of supporting samples."""
    x1, y1, x2, y2 = box
    horizontal = side in ("top", "bottom")
    length = (x2 - x1) if horizontal else (y2 - y1)
    edge = {"top": y1, "bottom": y2, "left": x1, "right": x2}[side]
    reach = int(band * length)
    points = []
    along = np.linspace((x1 if horizontal else y1) + 0.15 * length, (x2 if horizontal else y2) - 0.15 * length, 60)
    for a in along.astype(int):
        lo, hi = max(edge - reach, 0), min(edge + reach, (seam.shape[0] if horizontal else seam.shape[1]) - 1)
        profile = seam[lo:hi, a] if horizontal else seam[a, lo:hi]
        if profile.size == 0 or profile.max() <= 0:
            continue
        # The seam is the dark line nearest the floor with a clear response:
        # walk from the floor side outward and take the first strong peak.
        strong = profile >= 0.5 * profile.max()
        order = np.arange(profile.size)
        inward = order[::-1] if side in ("top", "left") else order
        first = next(i for i in inward if strong[i])
        peak = first
        while 0 <= peak + (1 if side in ("bottom", "right") else -1) < profile.size and \
                profile[peak + (1 if side in ("bottom", "right") else -1)] >= profile[peak]:
            peak += 1 if side in ("bottom", "right") else -1
        p = lo + peak
        points.append((a, p) if horizontal else (p, a))
    pts = np.array(points, np.float32)
    if len(pts) < 10:
        raise RuntimeError(f"Arena {side} edge not found")
    # Robust line: drop points far from the median offset, then fit.
    offsets = pts[:, 1] if horizontal else pts[:, 0]
    keep = np.abs(offsets - np.median(offsets)) < 0.03 * length + 2
    line = cv2.fitLine(pts[keep], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return line, float(keep.mean())


def _intersect(a, b) -> np.ndarray:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = a, b
    m = np.array([[vx1, -vx2], [vy1, -vy2]])
    t = np.linalg.solve(m, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def find_arena(bg: np.ndarray, side_cm: float, band: float = 0.15) -> tuple[Arena, dict]:
    """Arena from a background image, plus diagnostics (support per side, squareness)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    box = _rough_floor(gray)
    k = max(5, int(9 * bg.shape[1] / 640)) | 1
    seam = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    seam = seam.astype(np.float32)
    lines, support = {}, {}
    for side in ("top", "right", "left"):
        lines[side], support[side] = _fit_side(seam, side, box, band)
    # The bottom edge is the faintest (light falls off there), so use geometry:
    # the floor is a physical square, so its bottom seam lies about one floor
    # width below the top seam. Sweep lines parallel to the top seam around
    # that position and keep the one along which the seam is strongest.
    top_left, top_right = _intersect(lines["top"], lines["left"]), _intersect(lines["top"], lines["right"])
    width = float(np.linalg.norm(top_right - top_left))
    best_offset, best_score = None, -1.0
    for offset in np.arange(0.80 * width, 1.15 * width, 0.5):
        xs = np.linspace(top_left[0] + 0.15 * width, top_right[0] - 0.15 * width, 80)
        ys = top_left[1] + (xs - top_left[0]) * (top_right[1] - top_left[1]) / (top_right[0] - top_left[0]) + offset
        xi, yi = xs.astype(int), np.round(ys).astype(int)
        ok = (yi >= 0) & (yi < seam.shape[0])
        if ok.mean() < 0.9:
            continue
        score = float(seam[yi[ok], xi[ok]].mean())
        if score > best_score:
            best_offset, best_score = offset, score
    if best_offset is None:
        raise RuntimeError("Arena bottom edge not found")
    y_bottom = int(top_left[1] + best_offset)
    lines["bottom"], support["bottom"] = _fit_side(seam, "bottom", (box[0], box[1], box[2], y_bottom), 0.02)
    corners = np.array([_intersect(lines["top"], lines["left"]), _intersect(lines["top"], lines["right"]),
                        _intersect(lines["bottom"], lines["right"]), _intersect(lines["bottom"], lines["left"])])
    sides = [np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]
    diagnostics = {"rough_box": [int(v) for v in box], "edge_support": {k: round(v, 2) for k, v in support.items()},
                   "side_px": [round(s, 1) for s in sides], "squareness": round(min(sides) / max(sides), 3)}
    return Arena(corners, side_cm), diagnostics
