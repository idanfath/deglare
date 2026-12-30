import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from deglare.engine import Engine

ANGLES = np.linspace(0, 2 * np.pi, 12, endpoint=False)


def eye(cx, cy=51):
    corners = [[cx - 22, cy], [cx + 22, cy], [cx, cy + 6], [cx, cy - 6]]
    lids = np.stack([cx + 22 * np.cos(ANGLES), cy + 6 * np.sin(ANGLES)], 1)
    return np.float32([*corners, *lids])


def srgb(linear):
    return (np.clip(linear, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


class CorrectionTest(unittest.TestCase):
    def setUp(self):
        shade = np.linspace(1, 0.85, 280, dtype=np.float32)[None, :, None]
        self.skin = np.ones((130, 280, 3), np.float32) * [0.13, 0.2, 0.42] * shade
        self.glare = np.zeros_like(self.skin)
        self.glare[64:84, 60:100] = [0.05, 0.2, 0.17]
        self.eyes = [eye(82.5), eye(197.5)]

    def fix(self, linear):
        engine = Engine(SimpleNamespace(strength=1))
        roi = srgb(linear)
        return roi, roi + engine.correction(roi, self.eyes)

    def test_removes_added_light_in_any_exposure_and_white_balance(self):
        area = np.s_[66:82, 63:97]
        for gain in (0.3, 1, 1.5):
            for tint in ((1, 1, 1), (1.3, 1, 0.8), (0.7, 1, 1.15)):
                with self.subTest(gain=gain, tint=tint):
                    scale = gain * np.float32(tint)
                    clean = srgb(self.skin * scale)[area].astype(float)
                    before, after = self.fix((self.skin + self.glare) * scale)
                    error = np.abs(before[area] - clean).mean()
                    self.assertLess(np.abs(after[area] - clean).mean(), error * 0.3)

    def test_camera_noise_does_not_flicker(self):
        rng = np.random.default_rng(4)
        scene = (self.skin + self.glare).astype(np.float32)
        aperture = np.zeros(scene.shape[:2], np.uint8)
        for points in self.eyes:
            cv.fillConvexPoly(aperture, cv.convexHull(points.astype(np.int32)), 1)
        scene[aperture > 0] = [0.05, 0.07, 0.06]
        engine = Engine(SimpleNamespace(strength=1))
        before, after = [], []
        for _ in range(30):
            grain = rng.normal(0, 6, (33, 70, 3)).astype(np.float32)
            noise = cv.resize(grain, (280, 130), interpolation=cv.INTER_CUBIC)
            roi = np.clip(srgb(scene * 0.4) + noise, 0, 255).astype(np.uint8)
            before.append(roi.astype(np.float32))
            after.append(roi + engine.correction(roi, self.eyes))
        before, after = np.stack(before)[8:], np.stack(after)[8:]
        eyes = aperture > 0
        raw = before[:, eyes].std(axis=0).mean()
        self.assertLess(after[:, eyes].std(axis=0).mean(), raw * 1.12)
        change = (after - before)[:, eyes].mean(axis=2)
        self.assertLess((change - change.mean(axis=0) < -10).mean(), 0.002)

    def test_matches_noise_and_follows_movement(self):
        rng = np.random.default_rng(7)
        scene = (self.skin + self.glare) * 0.5
        engine = Engine(SimpleNamespace(strength=1))
        before, after = [], []

        def frame(linear):
            grain = rng.normal(0, 5, (33, 70, 3)).astype(np.float32)
            noise = cv.resize(grain, (280, 130), interpolation=cv.INTER_CUBIC)
            roi = np.clip(srgb(linear) + noise, 0, 255).astype(np.uint8)
            return roi.astype(np.float32), roi + engine.correction(roi, self.eyes)

        for _ in range(40):
            raw, fixed = frame(scene)
            before.append(raw)
            after.append(fixed)
        lens = np.s_[15:, 40:90, 50:115]
        raw = np.abs(np.diff(np.stack(before)[lens], axis=0)).mean()
        fixed = np.abs(np.diff(np.stack(after)[lens], axis=0)).mean()
        # Smoother lenses stand out from the skin, noisier ones flicker.
        self.assertGreater(fixed, raw * 0.6)
        self.assertLess(fixed, raw * 1.02)
        # A sudden bright object must appear in the same frame.
        scene[45:75, 60:100] = 0.6
        raw, fixed = frame(scene)
        inner = np.s_[50:70, 66:94]
        self.assertLess(np.abs(fixed[inner] - raw[inner]).mean(), 6)

    def test_keeps_white_haze_on_the_lens(self):
        haze = self.skin.astype(np.float32).copy()
        haze[20:100, 40:125] = haze[20:100, 40:125] * 0.8 + 0.08
        haze[70:80, 60:80] += 0.3
        before, after = self.fix(haze)
        self.assertLess(np.abs(after - before).max(), 3)

    def test_leaves_clean_skin_and_neutral_frames_alone(self):
        before, after = self.fix(self.skin)
        self.assertLess(np.abs(after - before).max(), 2)
        rim = self.skin.astype(np.float32).copy()
        cv.ellipse(rim, (82, 61), (46, 38), 0, 0, 360, (0.6, 0.6, 0.6), 3)
        before, after = self.fix(rim)
        ring = np.all(rim > 0.59, axis=2)
        self.assertLess(np.abs(after - before)[ring].mean(), 6)


if __name__ == "__main__":
    unittest.main()
