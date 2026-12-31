"""Capture outside the UI thread. Never queue stale camera frames."""

from contextlib import ExitStack
from copy import copy
from threading import Event, Thread
from time import monotonic

import numpy as np

from .camera import camera_error, open_camera, virtual_output
from .engine import Engine
from .media import prepare


class Stream(Thread):
    def __init__(self, options, device):
        super().__init__(daemon=True)
        self.options = copy(options)
        self.device = device
        self.stop = Event()
        self.latest = None
        self.error = None
        self.strength = options.strength
        self.mirror = options.mirror

    def run(self):
        try:
            self.capture()
        except Exception as exc:  # noqa: BLE001 - deliver native backend errors to the window
            self.error = str(exc) or type(exc).__name__

    def capture(self):
        opts = self.options
        # Start tracking even when the initial slider is at zero.
        opts.strength = 1.0
        with Engine(opts) as engine:
            epoch = monotonic()
            while not self.stop.is_set():
                active = self.device
                with ExitStack() as stack:
                    cam, fps = open_camera(stack, active, opts)
                    sink = None
                    engine.points = None
                    engine.next = 0
                    count = 0
                    start = monotonic()
                    rate = 0
                    while not self.stop.is_set() and active == self.device:
                        tick = monotonic()
                        ok, frame = cam.read()
                        if self.stop.is_set():
                            return
                        if not ok:
                            if not count and not rate:
                                raise camera_error(active)
                            raise RuntimeError("Camera stopped delivering frames")
                        if opts.mirror != self.mirror:
                            engine.points = None
                            engine.next = 0
                        opts.mirror = self.mirror
                        opts.strength = self.strength
                        original = prepare(frame, opts)
                        corrected = engine.apply(original.copy(), monotonic() - epoch)
                        if opts.virtual:
                            output = (
                                np.hstack((original, corrected))
                                if opts.compare
                                else corrected
                            )
                            if sink is None:
                                sink = virtual_output(stack, output, fps)
                            sink.send(output)
                        count += 1
                        now = monotonic()
                        if now - start >= 0.75:
                            rate = count / (now - start)
                            start, count = now, 0
                        self.latest = (active, original, corrected, engine.points, rate)
                        if opts.fps:
                            self.stop.wait(max(0, 1 / fps - (monotonic() - tick)))
