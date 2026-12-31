import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from deglare.cli import parser
from deglare.stream import Stream


@unittest.skipUnless(find_spec("PySide6"), "requires the gui extra")
class MonitorTest(unittest.TestCase):
    def test_controls_and_close(self):
        with patch.dict(
            os.environ,
            {"QT_QPA_PLATFORM": "offscreen", "QT_QPA_PLATFORM_PLUGIN_PATH": ""},
        ):
            from PySide6.QtCore import QPoint, Qt
            from PySide6.QtTest import QTest

            from deglare.ui.monitor import Monitor, QApplication

            app = QApplication.instance() or QApplication(["test"])
            opts = parser().parse_args(["live"])
            stream = Stream(opts, 0)
            frame = np.full((200, 320, 3), 123, np.uint8)
            eyes = np.array(
                [[[130.0, 60.0], [140.0, 60.0]], [[180.0, 60.0], [190.0, 60.0]]]
            )
            stream.latest = (0, frame, frame + 10, eyes, 29.8)
            window = Monitor(stream, {0: "First", 1: "Second"})
            window.show()
            window.refresh()
            app.processEvents()
            stage = window.stage
            self.assertEqual(stage.mode, "Split")
            QTest.mouseClick(stage, Qt.LeftButton, pos=QPoint(stage.width() // 3, 100))
            self.assertLess(stage.fraction, 0.4)
            window.slider.setValue(58)
            self.assertEqual(stream.strength, 0.58)
            window.mirror.click()
            self.assertTrue(stream.mirror)
            stream.latest = (0, frame, frame + 10, eyes, 29.8)
            window.refresh()
            stage.zoom.click()
            self.assertTrue(stage.zoomed)
            window.cycle()
            self.assertEqual(stage.mode, "Corrected")
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch(
                    "deglare.ui.monitor.QStandardPaths.writableLocation",
                    return_value=tmp,
                ),
            ):
                window.shot.click()
                saved = next(Path(tmp).rglob("*.png"))
                self.assertTrue(np.array_equal(cv.imread(str(saved)), frame + 10))
            window.sources.setCurrentIndex(1)
            self.assertEqual(stream.device, 1)
            self.assertFalse(window.shot.isEnabled())
            window.close()
            self.assertTrue(stream.stop.is_set())

    def test_ctrl_c_closes_and_releases_camera(self):
        script = """
import os, signal, threading, time
from unittest.mock import Mock, patch
import numpy as np
cam = Mock()
cam.isOpened.return_value = True
def read():
    time.sleep(0.02)
    return True, np.zeros((90, 160, 3), np.uint8)
cam.read.side_effect = read
threading.Timer(3, os.kill, (os.getpid(), signal.SIGINT)).start()
with (patch("cv2.VideoCapture", return_value=cam),
      patch("deglare.ui.monitor.devices", return_value={0: "Camera"}),
      patch("deglare.ui.monitor.camera_id", return_value=0),
      patch("deglare.camera.camera_id", return_value=0),
      patch("deglare.engine.Engine.locate", return_value=None)):
    from deglare.cli import run
    before = signal.getsignal(signal.SIGINT)
    run(["live", "--fps", "30"])
    assert signal.getsignal(signal.SIGINT) is before
cam.release.assert_called_once()
print("closed")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "DISPLAY": ":99"},
            capture_output=True,
            text=True,
            timeout=40,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("closed", result.stdout)
        self.assertNotIn("Traceback", result.stderr)
