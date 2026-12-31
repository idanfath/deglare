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
PAD = 9  # The widest filter radius used on a lens, plus one for rounding
EYES = ((33, 133, 145, 159), (362, 263, 374, 386))


def guided(guide, a, noise):
    """Smooth a while following edges in guide which stand out from the noise."""
    size = (5, 5)
    mg, ma = cv.blur(guide, size), cv.blur(a, size)
    slope = cv.blur(guide * a, size) - mg * ma
    slope /= cv.blur(guide * guide, size) - mg * mg + noise
    return cv.blur(slope, size) * guide + cv.blur(ma - slope * mg, size)


def excess(b, g, r, skin):
    """Green beyond any mix of skin and white. Haze, frames and eyes give zero."""
    kb, kg = skin
    return g - kg * r - (1 - kg) / (1 - kb) * (b - kb * r)


def lens_box(eye):
    """One lens and the cheek below it, with room for the filters around both."""
    cx, cy = eye[:2].mean(axis=0).astype(int)
    left, top = max(0, cx - 54 - PAD), max(0, cy - 35 - PAD)
    return np.s_[top : max(0, cy + 74 + PAD), left : max(0, cx + 55 + PAD)]


def lens_mask(eye, box):
    cx, cy = eye[:2].mean(axis=0)
    x, y = ((X[box] - cx) / 54) ** 2, ((Y[box] - cy - 10) / 45) ** 2
    return sat((1 - x * x - y * y) * 4)


def steady(light, average, grain):
    """Average camera noise over recent frames, but follow real movement at once.

    Grain is the usual change on the plain cheeks below the lenses, where movement
    is hard to see. A moving head is therefore not mistaken for a noisy camera.
    """
    if average is None:
        return light, None
    small = cv.resize(
        light - average, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA
    )
    level = cv.resize(average, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    change = np.abs(blur(small, 1)).max(axis=2) / (blur(level, 2).max(axis=2) + 0.01)
    now = float(np.median(change[55:, 22:118]))
    grain = (
        now if grain is None else grain + (min(now, max(grain, 0.01) * 2) - grain) * 0.1
    )
    # A plain float keeps the arrays in single precision, which is twice as fast.
    moving = sat(change / min(max(2.5 * grain, 0.02), 0.3) - 1)
    moving = cv.resize(cv.dilate(moving, np.ones((3, 3))), light.shape[1::-1])
    return average + (light - average) * (0.25 + 0.75 * moving)[:, :, None], grain


def reflection(light, eye, lens, previous):
    """Estimate the coloured light added by one lens.

    Also returns the measured colours for the next frame.
    """
    cx, cy = eye[:2].mean(axis=0)
    top, left = max(0, int(cy) + 58), max(0, int(cx) - 24)
    cheek = light[top : top + 16, left : max(0, int(cx) + 24)]
    if cheek.shape[0] < 6 or not cheek.shape[1]:
        return 0, previous
    tone = np.median(cheek.reshape(-1, 3), axis=0) + 1e-3
    f = light / tone[2]
    skin = np.minimum(tone[:2] / tone[2], 0.85)

    soft = blur(f, 1.2)
    b, g, r = cv.split(soft)
    green = excess(b, g, r, skin)
    inside = lens > 0.6
    # Lens coatings can shift the clean colour slightly away from green.
    offset = np.clip(np.quantile(green[inside] / (r[inside] + 0.05), 0.3), -0.05, 0.02)

    # Sharp steps in excess green are edges of a reflection and show its colour.
    dx, dy = (
        [cv.Sobel(z, -1, *axis)[inside] for z in (b, g, r, green)]
        for axis in ((1, 0), (0, 1))
    )
    steps = [np.concatenate(pair) for pair in zip(dx, dy)]
    weight = np.abs(steps[3]) * steps[3]
    total = float(np.sum(weight * steps[3]))
    typical = np.float32([0.3, 1, 0.9])
    typical /= excess(*typical, skin)
    prior = 5e-5 * len(weight)
    colour = np.float32([np.sum(weight * z) for z in steps[:3]]) + prior * typical
    colour = np.clip(colour / (total + prior), 0, typical * 1.6)
    colour = np.float32([*skin, offset, *colour])
    if previous is not None:
        colour = previous * 0.85 + colour * 0.15
    skin, offset, colour = colour[:2], colour[2], colour[3:]

    # Video stores colour at half resolution. Follow the sharper brightness.
    luma = f @ np.float32([0.07, 0.72, 0.21])
    grain = luma - blur(luma, 1.5)
    noise = 2e-4 + 3 * float(np.var(grain[top : top + 16, left : left + 48]))
    b, g, r = (guided(luma, z, noise) for z in cv.split(f))
    amount = excess(b, g, r, skin) - offset * r
    sb, sg, sr = cv.split(blur(f, 2))
    sure = excess(sb, sg, sr, skin) - offset * sr
    amount = np.maximum(amount, 0)
    # Lower blue and red by the reflection's colour, but never to black. A result
    # yellower than skin still holds some of the reflection, so lower red further.
    blue = b - np.minimum(amount * colour[0], 0.6 * b)
    red = r - np.minimum(amount * colour[2], 0.6 * r)
    red = np.maximum(np.minimum(red, blue / skin[0]), 0.4 * r)
    # Then set green so that only a mix of skin and white is left.
    rest = excess(blue, g, red, skin) - offset * red
    added = cv.merge([b - blue, np.maximum(rest, 0), r - red])
    gate = lens * sat((sure - 0.04 * sr - 0.01) / 0.05)
    return added * (gate * tone[2])[:, :, None], np.float32([*skin, offset, *colour])


class Engine:
    def __init__(self, opts):
        self.opts = opts
        self.points = None
        self.memory = [None, None]
        self.average = self.grain = None
        self.next = 0
        self.detected = self.checks = 0
        self.detector = None

    def __enter__(self):
        if self.opts.strength:
            with quiet_runtime():
                import mediapipe as mp

                self.mp = mp
                vision = mp.tasks.vision
                model = Path(__file__).with_name("data") / "face_landmarker.task"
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
        self.average, self.grain = steady(light, self.average, self.grain)
        delta = np.zeros_like(light)
        for i, eye in enumerate(eyes):
            box = lens_box(eye)
            raw, lens = light[box], lens_mask(eye, box)
            if not lens.any():
                continue
            base = raw + (self.average[box] - raw) * lens[:, :, None]
            corner = np.float32([box[1].start, box[0].start])
            added, self.memory[i] = reflection(base, eye - corner, lens, self.memory[i])
            # Return most of the original grain after correction, so that the lenses
            # match the skin around them without the correction amplifying it.
            grain = np.clip((raw + 0.004) / (base + 0.004), 0.5, 2)
            out = np.maximum((base - added) * (0.3 + 0.7 * grain), 0)
            delta[box] += (cv.pow(out, 1 / 2.2) * 255 - roi[box]) * (lens > 0)[
                :, :, None
            ]
        return delta

    def apply(self, frame, clock):
        if not self.detector:
            return frame
        if self.points is None:
            self.memory = [None, None]
            self.average = self.grain = None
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
        # Only the lenses change, so leave the rest of the frame alone.
        back = cv.invertAffineTransform(mat)
        x, y, w, h = cv.boundingRect(delta.any(axis=2).astype(np.uint8))
        if not w:
            return frame
        corners = np.float32(
            [[[x - 1, y - 1], [x + w, y - 1], [x - 1, y + h], [x + w, y + h]]]
        )
        x, y, w, h = cv.boundingRect(cv.transform(corners, back))
        x0, y0 = max(0, x), max(0, y)
        part = crop[y0 : max(0, y + h), x0 : max(0, x + w)]
        if not part.size:
            return frame
        back[:, 2] -= [x0, y0]
        change = cv.warpAffine(delta, back, part.shape[1::-1])
        cv.add(part, change * self.opts.strength, dst=part, dtype=cv.CV_8U)
        return frame
