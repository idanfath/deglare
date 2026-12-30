"""Track one face and reduce reflected light below the eyelids."""

import os
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np


@contextmanager
def quiet_runtime():
    # LiteRT writes initialization diagnostics directly to fd 2.
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def sat(a):
    return np.clip(a, 0.0, 1.0)


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


Y, X = np.mgrid[:110, :280].astype("float32")
EYES = ((33, 133, 145, 159), (362, 263, 374, 386))


def correction(roi, eyes):
    f = roi.astype(np.float32)
    b, g, r = cv.split(f)
    out = f.copy()
    detail = (g - blur(g, 1.1)) * 0.36
    for cx, cy, lower in eyes:
        x, y = X - cx, Y - cy
        lens = sat((1 - (x / 48) ** 2 - ((y - 2) / 37) ** 2) * 4)
        # Only neutralize a colour cast over the pupil. The lower lens
        # can also be reconstructed from nearby cheek colour.
        yellow = sat((g - b - 10) / 16) * sat((39 - r + g) / 19)
        white = sat((g - 140) / 45) * sat((38 - r + g) / 23)
        if np.max((yellow + white) * lens) < 0.22:
            continue
        excess = blur(yellow, 1.25) * lens
        glare = excess * np.maximum(0, g - r + 24)
        out -= glare[:, :, None] * np.float32([0.18, 1, 0.36])
        cheek = f[int(cy) + 38 : int(cy) + 54, int(cx) - 21 : int(cx) + 21]
        if not cheek.size:
            continue
        tone = np.median(cheek.reshape(-1, 3), axis=0)
        skin = tone + np.clip((y - 38) * 0.95, -42, 0)[:, :, None]
        skin += np.clip(blur(f, 5) - skin, -16, 16) * 0.32
        patch = blur(cv.dilate(np.maximum(yellow, white), np.ones((7, 7), np.uint8)), 2)
        rim = sat((g - blur(g, 3) - 6) / 20) * sat((g - 125) / 36) * sat((y - 17) / 9)
        guard = sat((Y - lower + 3 - 3 * np.exp(-((x / 25) ** 2))) / 5)
        alpha = lens * guard * patch * sat((r - 58) / 42) * (1 - rim)
        out += (skin + detail[:, :, None] - out) * alpha[:, :, None]
    return out - f


class Engine:
    def __init__(self, opts):
        self.opts = opts
        self.points = None
        self.next = 0
        self.detected = self.checks = 0
        self.detector = None

    def __enter__(self):
        if self.opts.strength:
            with quiet_runtime():
                import mediapipe as mp

                self.mp = mp
                vision = mp.tasks.vision
                model = Path(__file__).with_name("face_landmarker.task")
                self.detector = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=1,
                    )
                )
        return self

    def __exit__(self, *args):
        if self.detector:
            with quiet_runtime():
                self.detector.close()

    def locate(self, frame, clock):
        h, w = frame.shape[:2]
        tw, th = self.opts.process_resolution
        scale = min(1, tw / w, th / h)
        small = cv.resize(
            frame,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv.INTER_LINEAR,
        )
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=cv.cvtColor(small, cv.COLOR_BGR2RGB),
        )
        faces = self.detector.detect_for_video(
            image, round(clock * 1000)
        ).face_landmarks
        self.checks += 1
        if not faces:
            return None
        self.detected += 1
        pts = np.float32(
            [[(faces[0][i].x * w, faces[0][i].y * h) for i in eye] for eye in EYES]
        )
        return pts

    def apply(self, frame, clock):
        if not self.detector:
            return frame
        if clock + 1e-7 >= self.next:
            self.points = self.locate(frame, clock)
            period = 1 / self.opts.process_fps
            self.next = (int((clock + 1e-7) / period) + 1) * period
        if self.points is None:
            return frame
        eyes = self.points
        centers = eyes[:, :2].mean(axis=1)
        dx, dy = centers[1] - centers[0]
        dist = np.hypot(dx, dy)
        if dist < 20 or dx < dist * 0.65:
            return frame
        mx, my = centers.mean(axis=0)
        x0, y0 = max(0, int(mx - dist * 1.6)), max(0, int(my - dist * 1.1))
        crop = frame[y0 : int(my + dist * 1.1), x0 : int(mx + dist * 1.6)]
        if not crop.size:
            return frame
        mat = np.float32([[dx, dy, 0], [-dy, dx, 0]]) * (115 / dist**2)
        mat[:, 2] = [140, 51] - mat[:, :2] @ [mx - x0, my - y0]
        local = cv.transform(eyes - [x0, y0], mat)
        params = [(*e[:2].mean(axis=0), e[2, 1]) for e in local]
        roi = cv.warpAffine(crop, mat, (280, 110), borderMode=cv.BORDER_REPLICATE)
        delta = correction(roi, params)
        change = cv.warpAffine(delta, cv.invertAffineTransform(mat), crop.shape[1::-1])
        crop[:] = np.clip(crop + change * self.opts.strength + 0.5, 0, 255)
        return frame
