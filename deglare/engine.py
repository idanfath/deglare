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


Y, X = np.mgrid[:130, :280].astype("float32")
LINEAR = (np.arange(256, dtype=np.float32) / 255) ** 2.2
RIDGE = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
# Outer and inner corners, lid midpoints, then the rest of each eyelid contour.
EYES = (
    (33, 133, 145, 159, 7, 163, 144, 153, 154, 155, 173, 157, 158, 160, 161, 246),
    (362, 263, 374, 386, 382, 381, 380, 373, 390, 249, 466, 388, 387, 385, 384, 398),
)


def guided(guide, a, noise):
    """Smooth a while following edges in guide which stand out from the noise."""
    size = (5, 5)
    mg, ma = cv.blur(guide, size), cv.blur(a, size)
    slope = cv.blur(guide * a, size) - mg * ma
    slope /= cv.blur(guide * guide, size) - mg * mg + noise
    return cv.blur(slope, size) * guide + cv.blur(ma - slope * mg, size)


def calibrate(soft, base, skin):
    """Measure skin and reflection colours in one lens.

    Returns blue/red and green/red of the skin, then two weights which predict
    the red part of a reflection from its excess green and blue.
    """
    b, g, r = cv.split(soft)
    lit = skin & (r > 0.25)
    if np.count_nonzero(lit) < 200:
        return None
    # Skin behind a lens is a little less red than the bare cheek below it.
    kg = np.clip(np.quantile(g[lit] / r[lit], 0.25), base[1], base[1] * 1.22)
    clean = lit & (g < r * kg * 1.08)
    kb = base[0]
    if np.count_nonzero(clean) > 50:
        kb = np.clip(np.median(b[clean] / r[clean]), base[0] * 0.9, base[0] * 1.5)
    # Skin changes slowly, so sharp steps in excess green are reflections.
    steps = [
        np.concatenate([cv.Sobel(z, -1, 1, 0)[skin], cv.Sobel(z, -1, 0, 1)[skin]])
        for z in (g - kg * r, b - kb * r, r)
    ]
    a = np.stack(steps[:2], 1)
    weighted = a * np.abs(a[:, :1])
    ridge = np.eye(2) * len(a) * 2e-4
    prior = [0.85 / (1 - 0.85 * min(kg, 0.8)), 0]
    weights = np.linalg.solve(
        weighted.T @ a + ridge, weighted.T @ steps[2] + ridge @ prior
    )
    return np.float32([kb, kg, *weights])


def reflection(light, eye, memory):
    """Estimate the light added by one lens.

    Also returns the measured colours and eye correction for the next frame.
    """
    previous, eased = memory
    cx, cy = eye[:2].mean(axis=0)
    x, y = X - cx, Y - cy
    lens = sat((1 - (x / 54) ** 4 - ((y - 10) / 45) ** 4) * 4)
    top, left = max(0, int(cy) + 58), max(0, int(cx) - 24)
    cheek = light[top : top + 16, left : max(0, int(cx) + 24)]
    if cheek.shape[0] < 6 or not cheek.shape[1]:
        return 0, memory
    tone = np.median(cheek.reshape(-1, 3), axis=0) + 1e-3
    f = light / tone[2]
    base = tone / tone[2]
    soft = blur(f, 1.2)
    b, g, r = cv.split(soft)

    # Clear frames are bright neutral ridges. Green ridges are reflections.
    rim = cv.morphologyEx(blur(f[:, :, 0], 0.7), cv.MORPH_TOPHAT, RIDGE) / base[0]
    rim = blur(cv.dilate(sat((rim - 0.45) * 2.5), np.ones((3, 3))), 0.8)
    rim *= 1 - sat(((g - (b + r) / 2) / (g + 1e-3) - 0.04) / 0.08)
    hull = np.zeros(lens.shape, np.float32)
    contour = cv.convexHull(np.round(eye).astype(np.int32))
    cv.fillConvexPoly(hull, contour, 1.0)
    skin = (lens > 0.6) & (rim < 0.1) & (cv.dilate(hull, np.ones((7, 7))) < 0.5)

    colour = calibrate(soft, base, skin)
    if colour is None:
        colour = previous
    elif previous is not None:
        colour = previous * 0.92 + colour * 0.08
    if colour is None:
        return 0, (None, None)
    kb, kg, wg, wb = colour

    # Video stores colour at half resolution. Follow the sharper brightness.
    luma = f @ np.float32([0.07, 0.72, 0.21])
    grain = luma - blur(luma, 1.5)
    noise = 2e-4 + 3 * float(np.var(grain[top : top + 16, left : left + 48]))
    b, g, r = (guided(luma, z, noise) for z in cv.split(f))
    sb, sg, sr = cv.split(blur(f, 2))
    green, blue = g - kg * r, b - kb * r
    green = np.maximum(green, 0)
    red = np.clip(wg * green + wb * blue, 0.5 * green, 2.5 * green)
    # Limit all channels together, otherwise dark green patches are left behind.
    red = np.minimum(red, 0.6 * r)
    # Blue may go below zero to undo colour bleeding at the edges.
    out = cv.merge([blue + kb * red, green + kg * red, red])
    # Shaded skin above the eye is naturally less red.
    floor = 0.05 + 0.12 * sat((-8 - y) / 10)
    gate = sat((sg - kg * sr - floor * sr) / 0.05)
    # Reflections add light, so shadows around the eye cannot be one.
    gate *= sat((sr + sg - 0.2) / 0.2)
    out *= gate[:, :, None]

    # Eye whites and irises are close to neutral instead of skin coloured. Where
    # the eye is yellower than skin, lids and lashes still follow the skin model.
    # Dark pixels are mostly noise, so decide from a smooth copy, fade out in the
    # shadows and never remove much brightness.
    cast = np.maximum(sg - np.minimum(sb, sr) * 1.06, 0)
    green = sat((sg / (sr + 0.02) - 0.82) / 0.2) * sat(
        (cast / (sg + 0.04) - 0.05) / 0.2
    )
    yellow = sat((kb / kg - sb / (sg + 0.02)) / 0.2) * (1 - green)
    grey = np.maximum(np.minimum(sb, sr) - cast * 0.3, sg * 0.5)
    eyeball = (cv.merge([sb, sg, sr]) - grey[:, :, None]) * green[:, :, None]
    eyeball += blur(out, 1.5) * yellow[:, :, None]
    # Average small changes between frames, since the region is aligned to the eyes.
    # Larger ones are blinks or moving reflections and apply at once.
    if eased is not None:
        delta = eyeball - eased
        change = np.abs(delta[:, :, 1])
        eyeball = eased + delta * (0.25 + 0.75 * sat(change / 0.1 - 1))[:, :, None]
    aperture = blur(hull, 1.0)[:, :, None]
    out += (eyeball - out) * aperture

    limit = 0.95 - 0.35 * aperture
    out = np.minimum(out * tone[2], light * limit)
    out *= lens[:, :, None] * (1 - rim[:, :, None] * (1 - aperture))
    return out, (colour, eyeball)


class Engine:
    def __init__(self, opts):
        self.opts = opts
        self.points = None
        self.memory = [(None, None)] * 2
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

    def correction(self, roi, eyes):
        light = LINEAR[roi]
        out = light.copy()
        for i, eye in enumerate(eyes):
            added, self.memory[i] = reflection(light, eye, self.memory[i])
            out -= added
        return np.maximum(out, 0) ** (1 / 2.2) * 255 - roi

    def apply(self, frame, clock):
        if not self.detector:
            return frame
        if self.points is None:
            self.memory = [(None, None)] * 2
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
        crop = frame[y0 : int(my + dist * 1.3), x0 : int(mx + dist * 1.6)]
        if not crop.size:
            return frame
        mat = np.float32([[dx, dy, 0], [-dy, dx, 0]]) * (115 / dist**2)
        mat[:, 2] = [140, 51] - mat[:, :2] @ [mx - x0, my - y0]
        local = cv.transform(eyes - [x0, y0], mat)
        roi = cv.warpAffine(crop, mat, (280, 130), borderMode=cv.BORDER_REPLICATE)
        delta = self.correction(roi, local)
        change = cv.warpAffine(delta, cv.invertAffineTransform(mat), crop.shape[1::-1])
        crop[:] = np.clip(crop + change * self.opts.strength + 0.5, 0, 255)
        return frame
