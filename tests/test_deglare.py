import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from deglare.cli import parser, run
from deglare.engine import Engine
from deglare.ui import Panel, arguments


class DeglareTests(unittest.TestCase):
    def test_closed_qt_window(self):
        from deglare.media import show, window_visible
        from deglare.sample import player

        image = np.zeros((80, 160, 3), np.uint8)
        closed = cv2.error("NULL guiReceiver")
        closed.code = cv2.Error.StsNullPtr
        with (
            patch("cv2.imshow"),
            patch("cv2.waitKey", return_value=-1),
            patch("cv2.waitKeyEx", return_value=-1),
            patch("cv2.destroyAllWindows"),
            patch("cv2.getWindowProperty", side_effect=closed),
        ):
            self.assertFalse(show(image))
            opts = parser().parse_args(
                ["video", "clip.mp4", "--sample", "0", "--preview"]
            )
            self.assertEqual(
                player(opts, [cv2.imencode(".png", image)[1]], 15, 1),
                (opts.strength, False),
            )
        other = cv2.error("Unexpected backend error")
        other.code = cv2.Error.StsError
        with (
            patch("cv2.getWindowProperty", side_effect=other),
            self.assertRaises(cv2.error),
        ):
            window_visible("test")

    def test_tracking_budget(self):
        opts = parser().parse_args(["video", "abc.mp4", "--process-fps", "15"])
        engine = Engine(opts)
        engine.detector = True
        engine.locate = Mock(return_value=None)
        for i in range(30):
            engine.apply(None, i / 30)
        self.assertEqual(engine.locate.call_count, 15)

    def test_camera_loop_and_cleanup(self):
        cam = Mock()
        cam.read.return_value = (True, np.zeros((90, 160, 3), np.uint8))
        with (
            patch("deglare.camera.Path.exists", return_value=True),
            patch("cv2.VideoCapture", return_value=cam),
            patch("deglare.media.show", return_value=False) as show,
            patch.dict("os.environ", {"DISPLAY": ":99"}),
        ):
            run(
                ["live", "--device", "2", "--strength", "0", "--fps", "30", "--compare"]
            )
        cam.release.assert_called_once()
        self.assertEqual(show.call_args.args[0].shape, (90, 320, 3))

    def test_ui_args(self):
        panel = Panel({2: "USB"}, "mono")
        self.assertEqual(panel.mode, "live")
        self.assertFalse(panel.advanced)
        panel.values.update(virtual=True, rate=10, track="640x360", fps=30)
        parsed = parser().parse_args(arguments(panel))
        self.assertEqual((parsed.device, parsed.process_fps, parsed.fps), ("2", 10, 30))
        self.assertTrue(parsed.virtual)
        self.assertEqual(parsed.process_resolution, (640, 360))

    def test_photo_no_face_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "in.png"
            frame = np.full((160, 240, 3), 120, np.uint8)
            cv2.imwrite(str(image), frame)
            path = run(["photo", str(image), "--compare"])
            self.assertTrue(
                np.array_equal(cv2.imread(str(path)), np.hstack([frame, frame]))
            )
            with self.assertRaises(FileExistsError):
                run(["photo", str(image), "-o", str(image), "--strength", "0"])

    def test_video_audio_and_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=30",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=400",
                    "-t",
                    "1",
                    str(source),
                ],
                check=True,
            )
            output = run(
                [
                    "video",
                    str(source),
                    "--fps",
                    "15",
                    "--strength",
                    "0",
                    "--resolution",
                    "160x90",
                ]
            )
            streams = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-of",
                        "json",
                        "-show_streams",
                        str(output),
                    ]
                )
            )["streams"]
            self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
            self.assertEqual(
                (streams[0]["width"], streams[0]["height"], streams[0]["nb_frames"]),
                (160, 90, "15"),
            )

    def test_panel_centred_and_transparent(self):
        panel = Panel({}, "mono")
        lines = "".join(text for _, text in panel.draw(170, 42)).splitlines()
        self.assertIn("p Frame", lines[-1])
        self.assertTrue(lines[0] == "")
        rule = next(line for line in lines if "─" in line)
        self.assertEqual(len(rule) - len(rule.lstrip()), 170 - len(rule))
        panel.values.update(video="input.mov", out="full.mp4", preview=True)
        args = arguments(panel, sampling=True)
        self.assertNotIn("full.mp4", args)
        self.assertNotIn("--preview", args)

    def test_sample_time_and_bounds(self):
        import argparse

        from deglare.cli import timestamp

        self.assertEqual(timestamp("01:01:01.25"), 3661.25)
        self.assertEqual(timestamp("01:32.2"), 92.2)
        for bad in ("1:60", "-1", "nan", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                timestamp(bad)
        with self.assertRaises(ValueError):
            run(["video", "any.mp4", "--duration", "2"])

    def test_frame_and_clip_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=red:size=160x90:rate=30:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:size=160x90:rate=30:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=400:duration=2",
                    "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                    "-map",
                    "[v]",
                    "-map",
                    "2:a",
                    str(src),
                ],
                check=True,
            )
            args = [
                "video",
                str(src),
                "--sample",
                "00:01.2",
                "--strength",
                "0",
                "--save-sample",
            ]
            path = run(args + ["--compare"]).path
            im = cv2.imread(str(path))
            self.assertEqual(im.shape, (90, 320, 3))
            self.assertGreater(im[30, 20, 0], 240)
            out = run(args + ["--duration", "0.5", "--fps", "20"]).path
            streams = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(out)]
                )
            )["streams"]
            self.assertEqual(len(streams), 2)
            for stream in streams:
                self.assertAlmostEqual(float(stream["duration"]), 0.5, places=2)
            with self.assertRaises(ValueError):
                run(args + ["--duration", "31"])
            with self.assertRaises(ValueError):
                run(args + ["--sample", "10"])
