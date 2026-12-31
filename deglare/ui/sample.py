"""Bounded, silent terminal review. Saved clips use the normal audio/video encoder."""

import base64
import copy
import fcntl
import os
import select
import shutil
import struct
import subprocess as sp
import sys
import termios
import time
import tty
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from ..engine import Engine
from ..media import decoder, destination, transform, video, window_visible


@dataclass
class Review:
    strength: float
    path: Path | None = None


def export(o):
    still = o.duration is None
    suffix = ".png" if still else ".mp4"
    path = (
        (o.output or o.input.with_name(f"{o.input.stem}-sample-{o.sample:g}s" + suffix))
        .expanduser()
        .absolute()
    )
    if path.suffix.lower() not in (
        (".png", ".jpg", ".jpeg", ".webp") if still else (".mp4", ".mov", ".mkv")
    ):
        raise ValueError(
            "Choose an image extension for a frame or a video extension for a clip."
        )
    with destination(path) as tmp, Engine(o) as engine:
        if still:
            cmd, w, h, *_ = decoder(o, True)
            raw = sp.check_output(cmd)
            if len(raw) != w * h * 3:
                raise ValueError("No frame at this time. Try an earlier start.")
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
            result = transform(frame, o, engine, 0)
            if not cv.imwrite(str(tmp), result):
                raise RuntimeError("Could not save frame")
        else:
            video(o, engine, tmp)
    print(path)
    return path


def cache(o):
    opts = copy.copy(o)
    opts.compare = True
    opts.strength = 1.0
    opts.fps = min(15, o.fps or 15)
    cmd, w, h, fps, *_ = decoder(opts, o.duration is None)
    # Keep the review small even for 4K originals. Export uses the requested size.
    rw, rh = o.resolution or (w, h)
    scale = min(1, 960 / rw, 720 / rh)
    opts.resolution = (max(1, round(rw * scale)), max(1, round(rh * scale)))
    frames = []
    print("Preparing sample…", flush=True)
    with Engine(opts) as engine, sp.Popen(cmd, stdout=sp.PIPE) as proc:
        try:
            while True:
                raw = proc.stdout.read(w * h * 3)
                if not raw:
                    break
                if len(raw) != w * h * 3:
                    raise RuntimeError("Incomplete sample frame")
                frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
                pair = transform(frame, opts, engine, len(frames) / float(fps))
                frames.append(
                    cv.imencode(".jpg", pair, [cv.IMWRITE_JPEG_QUALITY, 95])[1]
                )
            if proc.wait():
                raise RuntimeError("FFmpeg could not read the sample")
        finally:
            if proc.poll() is None:
                proc.kill()
    if not frames:
        raise ValueError("No frames at this time. Try an earlier start.")
    return frames, float(fps), engine.detected


def kitty_image(im):
    data = base64.b64encode(
        cv.imencode(".png", im, [cv.IMWRITE_PNG_COMPRESSION, 1])[1]
    ).decode("ascii")
    commands = []
    for start in range(0, len(data), 4096):
        params = "a=T,f=100,i=4397,C=1,q=2," if not start else "q=2,"
        commands.append(
            f"\033_G{params}m={int(start + 4096 < len(data))};{data[start : start + 4096]}\033\\"
        )
    return "".join(commands)


def text_image(im, width, height):
    if shutil.which("chafa"):
        return (
            sp.check_output(
                [
                    "chafa",
                    "-f",
                    "symbols",
                    "--animate",
                    "off",
                    "-s",
                    f"{width}x{height}",
                    "-",
                ],
                input=cv.imencode(".png", im)[1].tobytes(),
            )
            .decode()
            .strip("\n")
        )
    # Half-block fallback for terminals without an image protocol.
    scale = min(width / im.shape[1], height * 2 / im.shape[0])
    small = cv.resize(
        im, (max(1, int(im.shape[1] * scale)), max(2, 2 * int(im.shape[0] * scale / 2)))
    )
    return "\n".join(
        "".join(
            f"\033[38;2;{r};{g};{b};48;2;{z};{y};{x}m▀"
            for (b, g, r), (x, y, z) in zip(top, bottom)
        )
        + "\033[0m"
        for top, bottom in zip(small[::2], small[1::2])
    )


def draw(im, subtitle, kitty, clip):
    cols, rows = shutil.get_terminal_size()
    if cols < 20 or rows < 8:
        print("\033[2J\033[HResize terminal", end="", flush=True)
        return
    body = rows - 5
    if kitty:
        _, _, pw, ph = struct.unpack(
            "HHHH", fcntl.ioctl(1, termios.TIOCGWINSZ, bytes(8))
        )
        cw, ch = (pw / cols if pw else 9), (ph / rows if ph else 18)
        scale = min((cols - 2) * cw / im.shape[1], body * ch / im.shape[0], 2)
        small = cv.resize(
            im, (max(1, int(im.shape[1] * scale)), max(1, int(im.shape[0] * scale)))
        )
        left = max(1, 1 + int((cols - small.shape[1] / cw) / 2))
        top = max(2, 2 + int((body - small.shape[0] / ch) / 2))
        image = f"\033[{top};{left}H" + kitty_image(small)
    else:
        art = text_image(im, cols - 2, body)
        image = "".join(
            f"\033[{i + 2};2H" + line for i, line in enumerate(art.splitlines()[:body])
        )
    hint = "B View   +/- Strength   S Save   Esc Back"
    if clip:
        hint += "   Space Pause/play   ← → Seek"
    print(
        "\033[H\033[2K"
        + subtitle[: cols - 1]
        + image
        + f"\033[{rows - 1};1H\033[0m\033[2K"
        + hint[: cols - 1],
        end="",
        flush=True,
    )


def player(o, frames, fps, detected):
    external = o.preview
    title = "Deglare   /   B View   +/- Strength   Space Pause   S Save   Esc Back"
    if not external:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
    kitty = bool(
        os.getenv("KITTY_WINDOW_ID") or os.getenv("TERM") == "xterm-kitty"
    ) and not os.getenv("TMUX")
    clip = len(frames) > 1
    playing = clip
    idx = 0
    view = 0
    strength = o.strength
    dirty = True
    last_size = None
    delete = "\033_Ga=d,d=I,i=4397,q=2;\033\\" if kitty else ""
    try:
        if not external:
            tty.setcbreak(fd)
            print("\033[?1049h\033[?25l", end="", flush=True)
        deadline = time.monotonic()
        while True:
            size = shutil.get_terminal_size()
            if size != last_size:
                if not external:
                    print(delete + "\033[2J", end="")
                last_size = size
                dirty = True
            if dirty:
                left, right = np.hsplit(cv.imdecode(frames[idx], cv.IMREAD_COLOR), 2)
                corrected = cv.addWeighted(left, 1 - strength, right, strength, 0)
                im = (np.hstack((left, corrected)), corrected, left)[view]
                label = ("Original  |  Corrected", "Corrected", "Original")[view]
                status = f"  {o.sample + idx / fps:.2f}s    {label}    {strength:.0%}"
                if not detected:
                    status += "    No face detected"
                elif clip:
                    status += "    " + ("Playing" if playing else "Paused")
                if external:
                    ratio = min(1, 1440 / im.shape[1], 850 / im.shape[0])
                    preview = cv.resize(im, None, fx=ratio, fy=ratio)
                    preview = cv.copyMakeBorder(
                        preview, 38, 0, 0, 0, cv.BORDER_CONSTANT
                    )
                    cv.putText(
                        preview,
                        status,
                        (4, 25),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (246, 246, 246),
                        1,
                        cv.LINE_AA,
                    )
                    cv.imshow(title, preview)
                else:
                    draw(im, status, kitty, clip)
                dirty = False
            timeout = max(0, deadline + 1 / fps - time.monotonic()) if playing else 0.2
            key = None
            if external:
                code = cv.waitKeyEx(max(1, round(timeout * 1000)))
                if not window_visible(title):
                    return strength, False
                if code >= 0:
                    key = {65361: b"\x1b[d", 65363: b"\x1b[c"}.get(
                        code, bytes([code & 255])
                    )
            elif select.select([fd], [], [], timeout)[0]:
                key = os.read(fd, 1)
                if key == b"\x1b" and select.select([fd], [], [], 0.045)[0]:
                    key += os.read(fd, 2)
            if key is not None:
                key = key.lower()
                if key in (b"q", b"\x1b", b""):
                    return strength, False
                if key == b"s":
                    return strength, True
                if key == b"b":
                    view = (view + 1) % 3
                    last_size = None
                elif key in (b"+", b"=", b"-"):
                    strength = round(
                        max(0, min(1, strength + (-0.05 if key == b"-" else 0.05))), 3
                    )
                elif key == b" " and clip:
                    playing = not playing
                elif key in (b"\x1b[d", b"\x1b[c") and clip:
                    playing = False
                    idx = (idx + (-1 if key.endswith(b"d") else 1)) % len(frames)
                deadline = time.monotonic()
                dirty = True
            elif playing:
                now = time.monotonic()
                step = max(1, int((now - deadline) * fps))
                idx = (idx + step) % len(frames)
                deadline += step / fps
                dirty = True
    finally:
        if external:
            cv.destroyAllWindows()
        else:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            print(delete + "\033[0m\033[?25h\033[?1049l", end="", flush=True)


def sample(o):
    o.input = o.input.expanduser().resolve()
    if not o.input.is_file():
        raise FileNotFoundError(o.input)
    if o.duration is not None and not 0 < o.duration <= 30:
        raise ValueError(
            "Sample duration must be greater than zero and at most 30 seconds."
        )
    cv.setNumThreads(2)
    save = o.save_sample or o.output is not None
    if o.preview and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "Window preview requires a display. Remove --preview to use the terminal."
        )
    if not save or o.preview:
        if not o.preview and not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError("Use --save-sample or -o when running without a terminal.")
        o.strength, requested = player(o, *cache(o))
        save = save or requested
        o.preview = False
    return Review(o.strength, export(o) if save else None)
