import io
import json
import os
import subprocess
import tempfile
import termios
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from deglare.cli import parser, run
from deglare.engine import Engine
from deglare.ui.menu import Panel, arguments, settings


class DeglareTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("deglare.ui.menu.config", self.folder / "theme"))
        self.settings = self.folder / "settings.json"

    def test_settings_round_trip(self):
        panel = Panel({1: "First", 2: "USB  (/dev/video2)"}, "amber")
        panel.select_camera(2)
        panel.values.update(
            photo="private.png",
            video="clip.mp4",
            out="out.mp4",
            strength=73,
            preset="custom",
            res="1280x720",
            fps=25,
            track="480x270",
            rate=5,
            mirror=True,
            compare=True,
            preview=True,
            virtual=True,
            monitor=False,
        )
        panel.mode = "photo"
        panel.save()
        data = json.loads(self.settings.read_text())
        self.assertFalse({"photo", "video", "out", "mode", "theme"} & data.keys())
        self.assertEqual((data["camera"], data["camera_name"]), (2, "USB"))
        for cameras in ({}, {2: "Other", 3: "Deglare  (/dev/video3)"}):
            missing = Panel(cameras, saved=settings())
            self.assertEqual(missing.values["device"], next(iter(cameras), None))
            missing.save()
            self.assertEqual(json.loads(self.settings.read_text()), data)
        restored = Panel({2: "Other", 4: "USB  (/dev/video4)"}, saved=settings())
        self.assertEqual(restored.mode, "live")
        self.assertEqual(
            restored.values, dict(panel.values, device=4, photo="", video="", out="")
        )
        panel.advanced = True
        panel.cursor = len(panel.rows()) - 1
        panel.change(1)
        self.assertEqual(panel.theme, "amber")
        self.assertEqual(
            panel.values,
            dict(
                Panel({1: "First"}).values,
                photo="private.png",
                video="clip.mp4",
                out="out.mp4",
            ),
        )

    def test_invalid_settings(self):
        defaults = Panel({1: "USB"}).values
        for bad in ("{", "null", "[]", "1", '{"strength": true}', '{"strength": 101}'):
            self.settings.write_text(bad)
            panel = Panel({1: "USB"}, saved=settings())
            self.assertEqual(panel.values, defaults)
        self.settings.write_text(
            json.dumps(
                {
                    "camera": [],
                    "camera_name": {},
                    "preset": [],
                    "res": 10,
                    "fps": 10.0,
                    "rate": 8,
                    "track": "tiny",
                    "strength": 27,
                    "mirror": 1,
                    "compare": True,
                    "virtual": "yes",
                    "monitor": False,
                    "preview": [],
                    "unknown": True,
                }
            )
        )
        panel = Panel({1: "USB"}, saved=settings())
        self.assertEqual(panel.values, dict(defaults, strength=27, compare=True))
        with patch("pathlib.Path.replace", side_effect=PermissionError):
            panel.save()
        self.assertIn("unknown", self.settings.read_text())

    def test_start_and_live_settings(self):
        def process(opts):
            self.assertEqual(opts.device, "4")
            self.assertEqual(opts.strength, 0.85)
            self.assertTrue(opts.no_preview)
            self.assertTrue(opts.virtual)
            opts.strength = 0.62
            opts.mirror = True
            raise KeyboardInterrupt

        with (
            patch("deglare.camera.devices", return_value={4: "USB"}) as devices,
            patch("deglare.media.process") as backend,
            patch("sys.stdin", None),
        ):
            run(["start"])
            self.assertFalse(backend.call_args.args[0].no_preview)
            self.settings.write_text('{"virtual": true, "monitor": false}')
            backend.side_effect = process
            with self.assertRaises(KeyboardInterrupt):
                run(["start"])
            data = json.loads(self.settings.read_text())
            self.assertEqual(data["strength"], 62)
            self.assertTrue(data["mirror"])
            backend.side_effect = None
            with patch("deglare.ui.menu.settings", side_effect=AssertionError):
                run(["live", "--device", "1"])
            self.assertFalse(backend.call_args.args[0].mirror)
            self.assertEqual(json.loads(self.settings.read_text()), data)
            devices.return_value = {5: "Deglare"}
            with self.assertRaisesRegex(ValueError, "No camera"):
                run(["start"])

    def test_menu_after_live(self):
        def process(opts):
            opts.mirror = True
            opts.strength = 0.48

        with (
            patch("deglare.camera.devices", return_value={1: "USB"}),
            patch("deglare.ui.menu.screen", side_effect=["run", "quit"]) as screen,
            patch("deglare.media.process", side_effect=process),
            patch("sys.stdin") as stdin,
            patch("sys.stdout") as stdout,
        ):
            stdin.isatty.return_value = stdout.isatty.return_value = True
            run([])
        values = screen.call_args.args[0].values
        self.assertTrue(values["mirror"])
        self.assertEqual(values["strength"], 48)
        self.assertEqual(settings()["strength"], 48)

    def test_camera_holder(self):
        from deglare import camera

        node = "/dev/video42"

        def holder(pid, name):
            folder = self.folder / str(pid)
            (folder / "fd").mkdir(parents=True)
            (folder / "comm").write_text(name + "\n")
            (folder / "fd/3").symlink_to(node)
            return folder

        with patch.object(camera, "PROC", self.folder):
            holder(os.getpid(), "self")
            self.assertIsNone(camera.holder(node))
            app = holder(os.getpid() + 1, "Discord")
            self.assertEqual(camera.holder(node), "Discord")
            (app / "comm").write_text("pipewire")
            graph = [
                {
                    "id": 1,
                    "type": "PipeWire:Interface:Node",
                    "info": {
                        "props": {"media.class": "Video/Source", "api.v4l2.path": node}
                    },
                },
                {
                    "id": 2,
                    "type": "PipeWire:Interface:Node",
                    "info": {
                        "props": {
                            "media.class": "Stream/Input/Video",
                            "application.name": "OBS",
                            "node.name": "obs-stream",
                        }
                    },
                },
                {
                    "type": "PipeWire:Interface:Link",
                    "info": {"output-node-id": 1, "input-node-id": 2},
                },
            ]
            with patch(
                "subprocess.check_output", return_value=json.dumps(graph)
            ) as dump:
                self.assertEqual(camera.holder(node), "OBS")
                self.assertLessEqual(dump.call_args.kwargs["timeout"], 2)
                del graph[1]["info"]["props"]["application.name"]
                dump.return_value = json.dumps(graph)
                self.assertEqual(camera.holder(node), "obs-stream")
                del graph[1]["info"]["props"]["node.name"]
                dump.return_value = json.dumps(graph)
                self.assertEqual(camera.holder(node), "another app")
                # PipeWire holds idle cameras open, which does not make them busy.
                graph.pop()
                dump.return_value = json.dumps(graph)
                self.assertIsNone(camera.holder(node))
                dump.side_effect = FileNotFoundError
                self.assertIsNone(camera.holder(node))

    def test_busy_camera(self):
        from deglare import camera
        from deglare.stream import Stream

        opts = parser().parse_args(["live", "--virtual", "--no-preview"])
        with (
            patch("sys.stdin", None),
            patch("deglare.camera.camera_id", return_value=42),
            patch("cv2.VideoCapture") as capture,
            patch("os.path.exists", return_value=True),
            patch("os.access", return_value=True) as access,
            patch("pathlib.Path.read_text", return_value="HD Webcam"),
            patch("deglare.camera.holder", return_value="Discord") as holder,
            patch("deglare.stream.Engine"),
        ):
            cam = capture.return_value
            cam.read.return_value = False, None
            for opened in (True, False):
                cam.isOpened.return_value = opened
                with self.assertRaisesRegex(
                    RuntimeError, "HD Webcam is in use by Discord"
                ):
                    camera.live(opts, Mock(), Mock(), Mock())
                stream = Stream(opts, 42)
                stream.run()
                self.assertIn("in use by Discord", stream.error)
            self.assertEqual(cam.release.call_count, 4)
            holder.return_value = None
            self.assertNotIn("in use", str(camera.camera_error(42)))
            access.return_value = False
            self.assertIn("permissions", str(camera.camera_error(42)))

    def test_no_preview_keys(self):
        from deglare import camera

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        stdin = self.enterContext(os.fdopen(slave))
        original = termios.tcgetattr(slave)
        opts = parser().parse_args(
            ["live", "--virtual", "--no-preview", "--strength", "0"]
        )
        cam = Mock()
        engine = Mock()

        def read():
            os.write(master, next(keys))
            return True, "frame"

        cam.read.side_effect = read
        with (
            patch("sys.stdin", stdin),
            patch("sys.stderr", new_callable=io.StringIO) as status,
            patch("deglare.camera.open_camera", return_value=(cam, 30)),
            patch("deglare.camera.virtual_output"),
        ):
            for stop in (b"q", b"\x03"):
                opts.strength, opts.mirror = 0, False
                keys = iter([b"\x1b[Cm", stop])
                transform = Mock()
                camera.live(opts, engine, transform, Mock())
                transform.assert_called_once()
                self.assertEqual(opts.strength, 0.05)
                self.assertTrue(opts.mirror)
                self.assertIsNone(engine.points)
                self.assertEqual(engine.next, 0)
                self.assertEqual(termios.tcgetattr(slave), original)
            self.assertIn("5%", status.getvalue())
            self.assertIn("fps", status.getvalue())
            for error in (RuntimeError, KeyboardInterrupt):
                keys = iter([b"\x1b[D"])
                with self.assertRaises(error):
                    camera.live(opts, engine, Mock(side_effect=error), Mock())
                self.assertEqual(opts.strength, 0)
                self.assertEqual(termios.tcgetattr(slave), original)

    def test_no_preview_without_terminal(self):
        from deglare import camera

        opts = parser().parse_args(["live", "--virtual", "--no-preview"])
        cam = Mock()
        cam.read.side_effect = [(True, "frame"), KeyboardInterrupt]
        with (
            patch("sys.stdin", io.StringIO("q")) as pipe,
            patch("deglare.camera.open_camera", return_value=(cam, 30)),
            patch("deglare.camera.virtual_output") as output,
            self.assertRaises(KeyboardInterrupt),
        ):
            camera.live(opts, Mock(), Mock(), Mock())
        output.return_value.send.assert_called_once()
        self.assertEqual(pipe.read(), "q")

    def test_closed_qt_window(self):
        from deglare.media import show, window_visible
        from deglare.ui.sample import player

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
                [
                    "live",
                    "--basic",
                    "--device",
                    "2",
                    "--strength",
                    "0",
                    "--fps",
                    "30",
                    "--compare",
                ]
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

    def test_virtual_camera_is_our_own(self):
        import struct

        from deglare import camera

        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "control"
            with (
                patch.object(camera, "CONTROL", control),
                patch.object(camera.Path, "glob", return_value=[]),
                patch.object(camera.fcntl, "ioctl", return_value=7) as ioctl,
            ):
                with self.assertRaisesRegex(RuntimeError, "setup-camera.sh"):
                    camera.add_camera()
                control.touch()
                self.assertEqual(camera.add_camera(), 7)
                config = ioctl.call_args.args[2]
                self.assertIsInstance(config, bytearray)
                self.assertEqual(len(config), camera.ADD >> 16 & 0x3FFF)
                self.assertEqual(struct.unpack_from("i", config)[0], -1)
                self.assertEqual(config[8:40].rstrip(b"\0"), b"Deglare")
            nodes = []
            for number, name, state in (
                (2, "Phone camera (tab)", "output"),
                (3, "Deglare", "capture"),
                (4, "Deglare", "output"),
            ):
                node = Path(tmp) / f"video{number}"
                node.mkdir()
                (node / "name").write_text(name + "\n")
                (node / "state").write_text(state + "\n")
                nodes.append(node)
            with patch.object(camera.Path, "glob", return_value=nodes):
                self.assertEqual(camera.add_camera(), 4)

    def test_virtual_camera_frames(self):
        from deglare.camera import Output

        with (
            tempfile.NamedTemporaryFile() as node,
            patch("deglare.camera.fcntl.ioctl") as ioctl,
        ):
            sink = Output(node.name, 161, 91, 29.97)
            fmt, rate = (call.args for call in ioctl.call_args_list)
            for request, data in ((fmt[1], fmt[2]), (rate[1], rate[2])):
                self.assertEqual(len(data), request >> 16 & 0x3FFF)
            sink.send(np.full((91, 161, 3), 255, np.uint8))
            sink.file.close()
            data = Path(node.name).read_bytes()
            self.assertEqual(len(data), 160 * 90 * 3 // 2)
            self.assertEqual((data[0], data[-1]), (235, 128))

    def test_webcam_preview_toggle(self):
        panel = Panel({0: "Camera"}, "mono")
        panel.advanced = True

        def toggle(key):
            panel.cursor = [row[0] for row in panel.rows()].index(key)
            panel.change(1)

        self.assertNotIn("--no-preview", arguments(panel))
        toggle("monitor")
        self.assertTrue(panel.values["monitor"])
        self.assertIn("Virtual camera", panel.message)
        toggle("virtual")
        toggle("monitor")
        self.assertIn("--no-preview", arguments(panel))
        toggle("virtual")
        self.assertTrue(panel.values["monitor"])
        self.assertNotIn("--no-preview", arguments(panel))

    def test_mouse(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from deglare.ui.menu import screen

        def find(panel, text):
            lines = "".join(t for _, t in panel.draw(80, 40)).split("\n")
            y = next(i for i, line in enumerate(lines) if text in line)
            return lines[y].index(text), y

        def play(panel, *events, key="q"):
            codes = "".join(
                f"\033[<{button};{x + 1};{y + 1}{end}" for button, x, y, end in events
            )
            with (
                create_pipe_input() as pipe,
                create_app_session(input=pipe, output=DummyOutput()),
                patch("shutil.get_terminal_size", return_value=(80, 40)),
            ):
                pipe.send_text(codes + key)
                return screen(panel)

        def click(x, y):
            return (0, x, y, "M"), (0, x, y, "m")

        panel = Panel({}, "mono")
        self.assertEqual(play(panel, *click(*find(panel, "F5 Start"))), "run")
        self.assertEqual(play(panel, *click(*find(panel, "p Frame"))), "frame")
        self.assertEqual(play(panel, *click(*find(panel, "Mono"))), "theme")
        self.assertEqual(play(panel, *click(*find(panel, "Choose a file"))), "video")
        # Empty space must not reach the neighbouring Quit or Start controls.
        x, y = find(panel, "q Quit")
        for spot in ((x, 39), (79, y), (2, 0)):
            self.assertEqual(play(panel, *click(*spot), key="p"), "frame")
        play(panel, *click(*find(panel, "Balanced")))
        self.assertEqual(panel.values["preset"], "quality")
        play(panel, *click(*find(panel, "Side by side")))
        self.assertFalse(panel.values["compare"])
        self.assertEqual(panel.rows()[panel.cursor][0], "compare")
        x, y = find(panel, "━")
        play(panel, (0, x, y, "M"), (32, x + 40, y + 3, "M"), (0, x + 40, y + 3, "m"))
        self.assertEqual(panel.values["strength"], 100)
        play(panel, *click(x, y))
        self.assertEqual(panel.values["strength"], 0)
        panel.cursor = 0
        play(panel, (65, 10, 10, "M"), (65, 10, 10, "M"), (64, 10, 10, "M"))
        self.assertEqual(panel.cursor, 1)
        panel.advanced = True
        play(panel, *click(*find(panel, "Restore defaults")))
        self.assertEqual(panel.values["strength"], 85)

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
