import json
import os
import subprocess as sp
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from .engine import Engine


def prepare(frame, o):
    if o.resolution and o.resolution != frame.shape[1::-1]:
        w, h = o.resolution
        scale = min(w / frame.shape[1], h / frame.shape[0])
        image = cv.resize(
            frame,
            (
                max(1, round(frame.shape[1] * scale)),
                max(1, round(frame.shape[0] * scale)),
            ),
        )
        frame = np.zeros((h, w, 3), np.uint8)
        y, x = (h - image.shape[0]) // 2, (w - image.shape[1]) // 2
        frame[y : y + image.shape[0], x : x + image.shape[1]] = image
    if o.mirror:
        frame = cv.flip(frame, 1)
    return frame


def transform(frame, o, engine, clock):
    frame = prepare(frame, o)
    original = frame.copy() if o.compare else None
    result = engine.apply(frame, clock)
    return np.hstack((original, result)) if o.compare else result


def window_visible(title):
    # Qt may destroy its last window while waitKey is processing a close event.
    try:
        return cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) >= 1
    except cv.error as exc:
        if exc.code == cv.Error.StsNullPtr:
            return False
        raise


def show(frame, wait=1):
    title = "Deglare   /   Q to close"
    ratio = min(1, 1440 / frame.shape[1], 850 / frame.shape[0])
    cv.imshow(title, cv.resize(frame, None, fx=ratio, fy=ratio) if ratio < 1 else frame)
    while True:
        key = cv.waitKey(30 if not wait else wait) & 255
        if key in (27, ord("q")) or not window_visible(title):
            return False
        if wait or key != 255:
            return True


@contextmanager
def destination(path):
    if path.exists():
        raise FileExistsError(f"{path} already exists. Choose another output file.")
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / ("output" + path.suffix)
        yield tmp
        os.link(tmp, path)


def decoder(o, still=False):
    source = str(o.input)
    probe = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            source,
        ]
    )
    info = json.loads(probe)
    if not info["streams"]:
        raise ValueError("No video stream found")
    stream = info["streams"][0]
    w, h = stream["width"], stream["height"]
    if any(s.get("rotation", 0) % 180 for s in stream.get("side_data_list", [])):
        w, h = h, w
    try:
        fps = Fraction(str(o.fps or stream["avg_frame_rate"]))
    except (ValueError, ZeroDivisionError):
        fps = Fraction(30)
    if fps <= 0:
        fps = Fraction(30)
    filters = [] if still else [f"fps={fps}"]
    seek = [] if o.sample is None else ["-ss", str(o.sample)]
    limit = ["-t", str(o.duration)] if o.duration else []
    if stream.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        filters += [
            "zscale=t=linear:npl=310",
            "format=gbrpf32le",
            "zscale=p=bt709",
            "tonemap=hable:peak=10:desat=3",
            "zscale=t=bt709:m=bt709:r=tv",
            "format=yuv420p",
        ]
    decode = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *seek,
        "-i",
        source,
        "-map",
        "0:v:0",
        *(["-vf", ",".join(filters)] if filters else []),
        *(["-frames:v", "1"] if still else limit),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    return decode, w, h, fps, seek, limit


def video(o, engine, tmp):
    decode, w, h, fps, seek, limit = decoder(o)
    ow, oh = o.resolution or (w, h)
    if o.compare:
        ow *= 2
    encode = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{ow}x{oh}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        *seek,
        "-i",
        str(o.input),
        *limit,
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    count = 0
    with sp.Popen(decode, stdout=sp.PIPE) as reader:
        try:
            with sp.Popen(encode, stdin=sp.PIPE) as writer:
                try:
                    while True:
                        data = reader.stdout.read(w * h * 3)
                        if not data:
                            break
                        if len(data) != w * h * 3:
                            raise RuntimeError("Incomplete decoded frame")
                        frame = np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
                        result = transform(frame, o, engine, count / float(fps))
                        writer.stdin.write(result.tobytes())
                        count += 1
                        if o.preview and not show(result):
                            raise KeyboardInterrupt
                        if count % max(1, int(fps)) == 0:
                            print(
                                f"\r{count / float(fps):6.1f}s   {count} frames   {engine.detected}/{engine.checks} face detections",
                                end="",
                                file=sys.stderr,
                                flush=True,
                            )
                    writer.stdin.close()
                    if reader.wait() or writer.wait() or not count:
                        raise RuntimeError("FFmpeg failed to process this video")
                except BaseException:
                    writer.kill()
                    raise
        finally:
            if reader.poll() is None:
                reader.kill()
    print(file=sys.stderr)


def process(o):
    cv.setNumThreads(2)
    preview = not o.no_preview if o.mode == "live" else o.preview
    if preview and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("Preview requires a display")
    if o.mode == "live" and preview and not o.basic:
        from importlib.util import find_spec

        if find_spec("PySide6") is not None:
            from .ui.monitor import launch

            return launch(o)
    if o.mode != "live":
        o.input = o.input.expanduser().resolve()
        if not o.input.is_file():
            raise FileNotFoundError(o.input)
        photo = o.mode == "photo"
        dest = (
            (
                o.output
                or o.input.with_name(
                    o.input.stem + "-deglare" + (".png" if photo else ".mp4")
                )
            )
            .expanduser()
            .absolute()
        )
        if dest.suffix.lower() not in (
            (".png", ".jpg", ".jpeg", ".webp") if photo else (".mp4", ".mkv", ".mov")
        ):
            raise ValueError("Use PNG/JPEG/WebP for photos or MP4/MKV/MOV for video")
    try:
        with ExitStack() as stack:
            strength = o.strength
            try:
                # Start tracking even at zero when the arrow keys can raise it.
                if (
                    o.mode == "live"
                    and o.no_preview
                    and sys.stdin
                    and sys.stdin.isatty()
                ):
                    o.strength = 1.0
                engine = stack.enter_context(Engine(o))
            finally:
                o.strength = strength
            if o.mode == "live":
                from .camera import live

                return live(o, engine, transform, show)
            with destination(dest) as tmp:
                if photo:
                    frame = cv.imread(str(o.input))
                    if frame is None:
                        raise ValueError("Cannot read image")
                    result = transform(frame, o, engine, 0)
                    if not cv.imwrite(str(tmp), result):
                        raise RuntimeError("Unable to save photo")
                    if o.preview:
                        show(result, 0)
                else:
                    video(o, engine, tmp)
            if engine.checks and not engine.detected:
                print("No face detected. No glare correction applied.", file=sys.stderr)
            print(dest)
            return dest
    finally:
        if preview:
            cv.destroyAllWindows()
