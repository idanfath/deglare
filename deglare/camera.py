import fcntl
import os
import struct
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv

LABEL = "Deglare"
CONTROL = Path("/dev/v4l2loopback")
ADD, REMOVE = 0x40487E01, 0x40047E02
SET_FORMAT, SET_RATE, VIDEO_OUTPUT = 0xC0D05605, 0xC0CC5616, 2


def devices():
    result = {}
    for path in sorted(Path("/sys/class/video4linux").glob("video[0-9]*")):
        node = Path("/dev") / path.name
        if not node.exists():
            continue
        try:
            with node.open("rb", buffering=0) as file:
                buf = bytearray(104)
                fcntl.ioctl(file, 0x80685600, buf)
                caps, dev = struct.unpack_from("II", buf, 84)
                if not (dev if caps & 0x80000000 else caps) & 0x1001:
                    continue
            name = (path / "name").read_text().strip()
        except OSError:
            continue
        result[int(path.name[5:])] = f"{name}  ({node})"
    return result


def camera_id(device):
    key = str(device).removeprefix("/dev/video")
    if not key.isdigit():
        raise ValueError("Use a device number from deglare list")
    if not Path("/dev/video" + key).exists():
        raise ValueError("Camera not found. Run deglare list.")
    return int(key)


def open_camera(stack, device, opts):
    cam = cv.VideoCapture(camera_id(device), cv.CAP_V4L2)
    stack.callback(cam.release)
    if not cam.isOpened():
        raise RuntimeError(
            "Camera unavailable. Check permissions or close other camera apps."
        )
    if opts.resolution:
        cam.set(cv.CAP_PROP_FRAME_WIDTH, opts.resolution[0])
        cam.set(cv.CAP_PROP_FRAME_HEIGHT, opts.resolution[1])
    if opts.fps:
        cam.set(cv.CAP_PROP_FPS, opts.fps)
    return cam, opts.fps or cam.get(cv.CAP_PROP_FPS) or 30


def add_camera():
    """Create a virtual camera of our own, so other apps keep theirs."""
    for path in Path("/sys/devices/virtual/video4linux").glob("video*"):
        try:
            ours = (path / "name").read_text().strip() == LABEL
            # Still there because a call app had it open when we last stopped.
            if ours and (path / "state").read_text().strip() == "output":
                return int(path.name[5:])
        except OSError:
            continue
    # Number, label, frame limits, buffers, openers, debug and capabilities.
    # Zero means the default. Only the number needs -1 to pick a free one.
    config = struct.pack("ii32s4I4i", -1, -1, LABEL.encode(), *[0] * 8)
    config = bytearray(config)  # With bytes, ioctl would not return the number.
    try:
        with CONTROL.open("rb", buffering=0) as file:
            number = fcntl.ioctl(file, ADD, config)
    except (FileNotFoundError, PermissionError) as exc:
        script = Path(__file__).with_name("data") / "setup-camera.sh"
        raise RuntimeError(
            f"The virtual camera needs a one-time setup: sudo sh '{script}'"
        ) from exc
    return number


def remove_camera(number):
    try:
        with CONTROL.open("rb", buffering=0) as file:
            fcntl.ioctl(file, REMOVE, number)
    except OSError:
        pass  # A call app still has it open. The next start uses it again.


class Output:
    """Write frames to a virtual camera as YUV 4:2:0, which every call app reads."""

    def __init__(self, device, width, height, fps):
        self.device = device
        # The format stores colour for every second pixel, so sizes must be even.
        self.width, self.height = width & ~1, height & ~1
        self.size = self.width * self.height * 3 // 2
        self.file = open(device, "r+b", buffering=0)  # noqa: SIM115 - closed by the caller
        try:
            self.configure(fps)
        except BaseException:
            self.file.close()
            raise

    def configure(self, fps):
        # struct v4l2_format: type, width, height, pixel format, field, row and image size
        fourcc = int.from_bytes(b"YU12", "little")
        fmt = bytearray(208)
        wanted = (self.width, self.height, fourcc)
        struct.pack_into(
            "I4x6I", fmt, 0, VIDEO_OUTPUT, *wanted, 1, self.width, self.size
        )
        try:
            fcntl.ioctl(self.file, SET_FORMAT, fmt)
        except OSError as exc:
            raise RuntimeError(f"{self.device} is in use by another app") from exc
        if struct.unpack_from("3I", fmt, 8) != wanted:
            raise RuntimeError(
                "A call app still uses the last video size. Turn its camera off first."
            )
        # struct v4l2_streamparm: type, two flags, then the time per frame
        parm = bytearray(204)
        struct.pack_into("5I", parm, 0, VIDEO_OUTPUT, 0, 0, 1000, round(fps * 1000))
        fcntl.ioctl(self.file, SET_RATE, parm)

    def send(self, frame):
        frame = frame[: self.height, : self.width]
        self.file.write(cv.cvtColor(frame, cv.COLOR_BGR2YUV_I420))


def virtual_output(stack, output, fps):
    number = add_camera()
    stack.callback(remove_camera, number)
    node = f"/dev/video{number}"
    # udev gives access to a new device a moment after it appears.
    for _ in range(60):
        if os.access(node, os.R_OK | os.W_OK):
            break
        time.sleep(0.05)
    h, w = output.shape[:2]
    sink = Output(node, w, h, fps)
    stack.callback(sink.file.close)
    print(f"Virtual camera: {LABEL} ({node})", flush=True)
    return sink


def live(opts, engine, transform, show):
    if opts.no_preview and not opts.virtual:
        raise ValueError("--no-preview requires --virtual")
    with ExitStack() as stack:
        cam, fps = open_camera(stack, opts.device, opts)
        start = time.monotonic()
        count = 0
        sink = None
        while True:
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Camera stopped delivering frames")
            now = time.monotonic() - start
            output = transform(frame, opts, engine, now)
            if opts.virtual:
                if sink is None:
                    sink = virtual_output(stack, output, fps)
                sink.send(output)
            count += 1
            if not opts.no_preview and not show(output):
                break
            if opts.fps:
                time.sleep(max(0, 1 / fps - (time.monotonic() - start - now)))
        print(f"{count} frames, {count / max(0.001, time.monotonic() - start):.1f} fps")
