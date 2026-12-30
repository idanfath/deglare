import fcntl
import struct
import time
from contextlib import ExitStack
from pathlib import Path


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
    import cv2 as cv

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


def virtual_output(stack, output, fps):
    import pyvirtualcam

    h, w = output.shape[:2]
    sink = stack.enter_context(
        pyvirtualcam.Camera(
            width=w,
            height=h,
            fps=fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
            backend="v4l2loopback",
        )
    )
    print("Virtual camera:", sink.device, flush=True)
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
            if sink:
                sink.sleep_until_next_frame()
            elif opts.fps:
                time.sleep(max(0, 1 / fps - (time.monotonic() - start - now)))
        print(f"{count} frames, {count / max(0.001, time.monotonic() - start):.1f} fps")
