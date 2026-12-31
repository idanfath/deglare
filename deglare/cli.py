import argparse
import math
import sys
from pathlib import Path

PRESETS = {
    "eco": ("640x360", 10),
    "balanced": ("960x540", 15),
    "quality": ("1280x720", 30),
}


def size(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if min(w, h) >= 16 and max(w, h) <= 8192:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, for example 1280x720")


def rate(value):
    n = float(value)
    if not 1 <= n <= 240:
        raise argparse.ArgumentTypeError("FPS must be between 1 and 240")
    return n


def timestamp(value):
    try:
        parts = value.split(":")
        if not 1 <= len(parts) <= 3 or not all(x.isdigit() for x in parts[:-1]):
            raise ValueError
        numbers = [float(x) for x in parts]
        if not all(math.isfinite(x) and x >= 0 for x in numbers) or any(
            x >= 60 for x in numbers[1:]
        ):
            raise ValueError
        return sum(x * 60**i for i, x in enumerate(reversed(numbers)))
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError("Use seconds, MM:SS or HH:MM:SS.sss") from None


def parser():
    p = argparse.ArgumentParser(
        prog="deglare",
        description="Reduce reflections on glasses. Run without arguments for the terminal UI.",
    )
    sub = p.add_subparsers(dest="mode")
    sub.add_parser("list", help="List Linux video capture devices")
    sub.add_parser("start", help="Start the webcam with saved settings")
    for mode, desc in [
        ("live", "Start a webcam"),
        ("photo", "Process a photo"),
        ("video", "Process a video with audio"),
    ]:
        q = sub.add_parser(mode, help=desc)
        if mode == "live":
            q.add_argument(
                "--basic",
                action="store_true",
                help="Use the lightweight OpenCV preview",
            )
            q.add_argument("--device", default="0", help="Camera number or /dev/videoN")
            q.add_argument(
                "--virtual", action="store_true", help="Send frames to v4l2loopback"
            )
            q.add_argument(
                "--no-preview", action="store_true", help="Only send to virtual camera"
            )
        else:
            q.add_argument("input", type=Path)
            q.add_argument(
                "-o",
                "--output",
                type=Path,
                help="New file path. Defaults to NAME-deglare.png or .mp4",
            )
            q.add_argument(
                "--preview", action="store_true", help="Show a preview window"
            )
        if mode == "video":
            q.add_argument(
                "--sample",
                type=timestamp,
                metavar="TIME",
                help="Preview a frame at seconds, MM:SS or HH:MM:SS",
            )
            q.add_argument(
                "--duration",
                type=timestamp,
                metavar="SECONDS",
                help="Loop a short clip instead of a still",
            )
            q.add_argument(
                "--save-sample",
                action="store_true",
                help="Save only the sample. Use -o for a custom path",
            )
        group = q.add_mutually_exclusive_group()
        for key, (res, fps) in PRESETS.items():
            group.add_argument(
                "--" + key,
                action="store_const",
                const=key,
                dest="preset",
                help=f"Track at up to {res}, {fps} fps",
            )
        q.set_defaults(preset="balanced")
        q.add_argument(
            "--strength",
            type=float,
            default=0.85,
            help="Correction from 0 to 1 (default 0.85)",
        )
        q.add_argument(
            "--resolution", type=size, help="Output dimensions, e.g. 1280x720"
        )
        q.add_argument(
            "--process-resolution",
            type=size,
            help="Face tracking size limit, e.g. 640x360",
        )
        if mode != "photo":
            q.add_argument("--fps", type=rate, help="Output frame rate")
            q.add_argument(
                "--process-fps", type=rate, help="Maximum detections per second"
            )
        q.add_argument("--mirror", action="store_true", help="Flip horizontally")
        q.add_argument(
            "--compare",
            action="store_true",
            help="Show original and corrected side by side",
        )
    return p


def run(args, *, on_live_end=None):
    opts = parser().parse_args(args)
    if opts.mode == "list":
        from .camera import devices

        cams = devices()
        print(
            "\n".join(f"{i}  {name}" for i, name in cams.items())
            or "No video capture devices found."
        )
        return
    if opts.mode == "start":
        from .ui.menu import start

        return start(run)
    if not opts.mode:
        from .ui.menu import interactive

        return interactive(run)
    if not 0 <= opts.strength <= 1:
        raise ValueError("Strength must be between 0 and 1")
    res, fps = PRESETS[opts.preset]
    opts.process_resolution = opts.process_resolution or size(res)
    opts.process_fps = getattr(opts, "process_fps", None) or fps
    if opts.mode == "video":
        if opts.sample is not None:
            from .ui.sample import sample

            return sample(opts)
        if opts.duration is not None or opts.save_sample:
            raise ValueError("--duration and --save-sample require --sample TIME")
    from .media import process

    try:
        return process(opts)
    finally:
        if on_live_end:
            on_live_end(opts)


def main():
    try:
        run(sys.argv[1:])
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary for native camera and codec errors
        print(f"Deglare: {exc}", file=sys.stderr)
        return 1
