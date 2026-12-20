import unittest

import cv2
import numpy as np
import pandas as pd

from behavision.open_field import analysis
from behavision.open_field.arena import Arena, find_arena


def square_arena(side_px=200, offset=50, side_cm=40.0):
    c = np.array([[offset, offset], [offset + side_px, offset], [offset + side_px, offset + side_px],
                  [offset, offset + side_px]], float)
    return Arena(c, side_cm)


def tracking_from_cm(points_cm, arena):
    px = arena.to_px(np.array(points_cm, float))
    n = len(px)
    return pd.DataFrame({"frame": np.arange(n), "time_s": np.arange(n) / 10, "tracked": True,
                         "body_x": px[:, 0], "body_y": px[:, 1], "x": px[:, 0], "y": px[:, 1]})


SETTINGS = {"center_fraction": 0.5, "corner_fraction": 0.25, "smooth_samples": 1, "max_gap_s": 1.0}


class ArenaTests(unittest.TestCase):
    def test_pixel_cm_round_trip(self):
        arena = square_arena()
        cm = arena.to_cm([[50, 50], [250, 250], [150, 150]])
        np.testing.assert_allclose(cm, [[0, 0], [40, 40], [20, 20]], atol=1e-6)
        np.testing.assert_allclose(arena.to_px(cm), [[50, 50], [250, 250], [150, 150]], atol=1e-6)

    def test_finds_drawn_arena(self):
        # Grey table, white box, white floor with a thin dark seam at its edge.
        image = np.full((480, 640, 3), 120, np.uint8)
        cv2.rectangle(image, (100, 60), (560, 440), (235, 235, 235), -1)  # box with walls
        cv2.rectangle(image, (150, 100), (450, 400), (250, 250, 250), -1)  # floor
        cv2.rectangle(image, (150, 100), (450, 400), (200, 200, 200), 1)  # seam
        arena, diagnostics = find_arena(image, 40.0)
        np.testing.assert_allclose(arena.corners, [[150, 100], [450, 100], [450, 400], [150, 400]], atol=3)
        self.assertGreater(diagnostics["squareness"], 0.95)


class ZoneTests(unittest.TestCase):
    def test_zones_are_exclusive_and_cover_floor(self):
        s = {**analysis.DEFAULTS, "side_cm": 40.0}
        xs, ys = np.meshgrid(np.linspace(0, 40, 81), np.linspace(0, 40, 81))
        zone, corner = analysis.zone_of(xs.ravel(), ys.ravel(), s)
        self.assertTrue(set(zone) <= {"center", "periphery", "corner"})
        self.assertTrue(((zone == "corner") == (corner != "")).all())
        self.assertEqual(analysis.zone_of(np.array([20.0]), np.array([20.0]), s)[0][0], "center")
        self.assertEqual(analysis.zone_of(np.array([1.0]), np.array([39.0]), s)[1][0], "bottom_left")
        self.assertEqual(analysis.zone_of(np.array([20.0]), np.array([1.0]), s)[0][0], "periphery")

    def test_overlapping_zones_rejected(self):
        arena = square_arena()
        with self.assertRaises(ValueError):
            analysis.analyze(tracking_from_cm([[1, 1], [2, 2]], arena), arena, 10,
                             {"center_fraction": 0.6, "corner_fraction": 0.25})


class MeasureTests(unittest.TestCase):
    def test_distance_time_and_corner_bouts(self):
        arena = square_arena()
        # 5 samples in top-left corner, walk to center along x then y, 5 samples in center.
        path = [[5, 5]] * 5 + [[5 + 5 * i, 5] for i in range(1, 4)] + [[20, 5 + 5 * i] for i in range(4)] + [[20, 20]] * 4
        result = analysis.analyze(tracking_from_cm(path, arena), arena, 10, SETTINGS)
        s = result["summary"]
        expected = 15 + 15  # 3 steps of 5 cm in x, then 15 cm in y
        self.assertAlmostEqual(s["total_distance_cm"], expected, places=3)
        self.assertAlmostEqual(s["distance_center_cm"] + s["distance_periphery_cm"] + s["distance_corner_cm"],
                               s["total_distance_cm"], places=1)
        self.assertAlmostEqual(s["time_center_s"] + s["time_periphery_s"] + s["time_corner_s"], s["duration_s"])
        bouts = result["corner_bouts"]
        self.assertEqual(len(bouts), 1)
        self.assertEqual(bouts.loc[0, "corner"], "top_left")
        self.assertAlmostEqual(bouts.loc[0, "entry_s"], 0.0)
        self.assertAlmostEqual(bouts.loc[0, "duration_s"], 0.5)  # samples 0-4; x = 10 cm is on the boundary -> periphery
        self.assertEqual(s["corner_bouts"], 1)
        self.assertEqual(s["corner_bouts_top_left"], 1)

    def test_short_gaps_filled_long_gaps_missing(self):
        arena = square_arena()
        t = tracking_from_cm([[20, 20]] * 40, arena)
        t.loc[5:7, "tracked"] = False  # 0.3 s gap -> filled
        t.loc[15:30, "tracked"] = False  # 1.6 s gap -> missing
        track = analysis.analyze(t, arena, 10, SETTINGS)["track"]
        self.assertTrue((track.loc[5:7, "zone"] == "center").all())
        self.assertTrue((track.loc[15:30, "zone"] == "missing").all())


if __name__ == "__main__":
    unittest.main()
