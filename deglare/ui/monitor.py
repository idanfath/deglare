"""Native webcam monitor. Only loaded on a graphical live session."""

import os
import signal
from datetime import datetime
from pathlib import Path

import cv2 as cv
from PySide6.QtCore import QRectF, QSize, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..camera import camera_id, devices
from ..media import destination
from ..stream import Stream

LOGO = str(Path(__file__).parents[1] / "data/filter.svg")
ICONS = {
    "mirror": "M12 3v18 M8 5 2 18h6Z M16 5l6 13h-6Z",
    "full": "M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5",
    "split": "M3 5h18v14H3Z M12 3v18",
    "zoom": "M17.5 10.5a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M16 16l5 5 M7.5 10.5h6 M10.5 7.5v6",
    "reset": "M4 10a8 8 0 1 1 1 7 M4 4v6h6",
    "camera": "M3 7h4l2-3h6l2 3h4v13H3Z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
}
STYLE = """
QWidget {background:#151517;color:#f4f4f6;font:13px "DejaVu Sans"}
QLabel {background:transparent}
QLabel#brand {font-size:17px;font-weight:600}
QPushButton,QComboBox {border:none; padding:6px 10px;border-radius:7px; min-height:21px}
QPushButton:hover,QComboBox:hover {background:#2a2a2e}
QPushButton:checked {background:#39393d;color:white}
QPushButton:disabled {color:#88888e}
QPushButton:focus, QComboBox:focus {border:1px solid #77777b}
QPushButton#shot {background:#f4f4f6;border-radius:19px;padding:0}
QPushButton#shot:hover {background:#d4d4d8}
QPushButton#zoom,QLabel#badge {background:rgba(16,16,19,210);border-radius:7px;padding:7px 11px;color:white;font-size:12px}
QPushButton#zoom:hover {background:#111113}
QFrame#nav,QFrame#nav QPushButton:!checked:!hover {background:#09090b;color:#bdbdc4;border-radius:8px}
QComboBox::drop-down {border:none;width:18px}
QComboBox QAbstractItemView {background:#242427;selection-background-color:#494950}
QSlider::groove:horizontal {height:4px;background:#424246;border-radius:2px}
QSlider::sub-page:horizontal {background:#f2f2f3;border-radius:2px}
QSlider::handle:horizontal {background:white;width:14px;margin:-5px 0;border-radius:7px}
"""


def icon(name):
    color = "#151517" if name == "camera" else "#f5f5f6"
    data = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{ICONS[name]}" fill="none" stroke="{color}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    pix = QPixmap(40, 40)
    pix.fill(Qt.transparent)
    with QPainter(pix) as painter:
        QSvgRenderer(data.encode()).render(painter)
    return QIcon(pix)


def button(name, tip, action, text=""):
    btn = QPushButton(text)
    if name:
        btn.setIcon(icon(name))
        btn.setIconSize(QSize(18, 18))
    btn.setToolTip(tip)
    btn.setAccessibleName(tip)
    btn.clicked.connect(action)
    return btn


def image(frame):
    return QImage(
        frame.data,
        frame.shape[1],
        frame.shape[0],
        frame.strides[0],
        QImage.Format_BGR888,
    )


class Stage(QWidget):
    def __init__(self):
        super().__init__()
        self.pair = None
        self.mode = "Split"
        self.fraction = 0.5
        self.zoomed = False
        self.center = None
        self.bounds = QRectF()
        self.status = QLabel("Connecting…", self)
        self.status.setObjectName("badge")
        self.status.setTextFormat(Qt.RichText)
        self.zoom = button(
            "zoom", "Toggle eye detail (Z)", self.inspect, "Inspect lenses"
        )
        self.zoom.setParent(self)
        self.zoom.setObjectName("zoom")
        self.zoom.setEnabled(False)
        self.setMinimumHeight(240)
        self.setMouseTracking(True)

    def inspect(self):
        if self.center is None and not self.zoomed:
            return
        self.zoomed = not self.zoomed
        self.zoom.setText("Full frame" if self.zoomed else "Inspect lenses")
        self.position_controls()
        self.update()

    def position_controls(self):
        self.status.adjustSize()
        self.zoom.adjustSize()
        self.status.move(14, self.height() - self.status.height() - 14)
        self.zoom.move(
            self.width() - self.zoom.width() - 14,
            self.height() - self.zoom.height() - 14,
        )

    def resizeEvent(self, event):
        self.position_controls()

    def present(self, pair):
        _, before, _, points, rate = pair
        self.pair = pair
        h, w = before.shape[:2]
        if points is not None:
            eyes = points[:, :2].mean(axis=1)
            loc = eyes.mean(axis=0)
            self.center = loc if self.center is None else self.center * 0.6 + loc * 0.4
        else:
            self.center = None
        self.zoom.setEnabled(self.center is not None or self.zoomed)
        state = (
            '<span style="color:#8be3b9">●</span> Face detected'
            if points is not None
            else "Searching for face"
        )
        text = f"{state} &nbsp; · &nbsp; {w} × {h}" + (
            f" &nbsp; · &nbsp; {rate:.0f} fps" if rate else ""
        )
        if self.status.text() != text:
            self.status.setText(text)
            self.position_controls()
        self.update()

    def mousePressEvent(self, event):
        if self.mode == "Split" and event.button() == Qt.LeftButton:
            self.move_split(event)

    def move_split(self, event):
        self.fraction = min(
            0.99,
            max(
                0.01,
                (event.position().x() - self.bounds.left())
                / max(1, self.bounds.width()),
            ),
        )
        self.update()

    def mouseMoveEvent(self, event):
        self.setCursor(Qt.SplitHCursor if self.mode == "Split" else Qt.ArrowCursor)
        if self.mode == "Split" and event.buttons() & Qt.LeftButton:
            self.move_split(event)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#080809"))
            if self.pair is None:
                return
            _, before, after, _, _ = self.pair
            h, w = before.shape[:2]
            src = QRectF(0, 0, w, h)
            if self.zoomed and self.center is not None:
                x, y = self.center
                sw, sh = w / 3.4, h / 3.4
                src = QRectF(
                    max(0, min(w - sw, x - sw / 2)),
                    max(0, min(h - sh, y - sh / 2)),
                    sw,
                    sh,
                )
            pair = self.mode == "Pair"
            scale = min(self.width() / (w * (2 if pair else 1)), self.height() / h)
            width, height = w * scale, h * scale
            rect = QRectF(
                (self.width() - width * (2 if pair else 1)) / 2,
                (self.height() - height) / 2,
                width,
                height,
            )
            self.bounds = rect
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(rect, image(after if self.mode == "Corrected" else before), src)
            if pair:
                p.drawImage(rect.translated(width, 0), image(after), src)
            if self.mode != "Split":
                return
            x = rect.x() + width * self.fraction
            p.save()
            p.setClipRect(QRectF(x, rect.top(), rect.right() - x, height))
            p.drawImage(rect, image(after), src)
            p.restore()
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(QRectF(x - 1, rect.top(), 2, height), Qt.white)
            y = rect.top() + height * 0.73
            p.setPen(Qt.NoPen)
            p.setBrush(Qt.white)
            p.drawEllipse(QRectF(x - 16, y - 16, 32, 32))
            p.setPen(QPen(QColor("#18181a"), 1.6))
            for sign in (-1, 1):
                for dy in (-4, 4):
                    p.drawLine(
                        round(x + sign * 3),
                        round(y + dy),
                        round(x + sign * 7),
                        round(y),
                    )
            for text, left in [("Original", 14), ("Corrected", self.width() - 108)]:
                box = QRectF(left, 14, 94, 30)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(16, 16, 19, 210))
                p.drawRoundedRect(box, 7, 7)
                p.setPen(Qt.white)
                p.drawText(box, Qt.AlignCenter, text)


class Monitor(QWidget):
    def __init__(self, stream, cameras):
        super().__init__()
        self.stream = stream
        self.interrupted = False
        self.setWindowTitle("Deglare")
        self.setWindowIcon(QIcon(LOGO))
        self.setStyleSheet(STYLE)
        self.resize(960, 666)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(16, 10, 16, 10)
        mark = QLabel()
        mark.setPixmap(QIcon(LOGO).pixmap(33, 24))
        head.addWidget(mark)
        head.addSpacing(13)
        brand = QLabel("Deglare")
        brand.setObjectName("brand")
        head.addWidget(brand)
        head.addStretch()
        self.sources = QComboBox()
        self.sources.setAccessibleName("Camera")
        self.sources.setMaximumWidth(280)
        for key, name in cameras.items():
            self.sources.addItem(f"{name.split('  (')[0]}   ·   {key}", key)
        self.sources.setCurrentIndex(self.sources.findData(stream.device))
        self.sources.currentIndexChanged.connect(self.switch)
        head.addWidget(self.sources)
        head.addStretch()
        self.mirror = button("mirror", "Mirror (M)", self.toggle_mirror)
        self.mirror.setCheckable(True)
        self.mirror.setChecked(stream.mirror)
        head.addWidget(self.mirror)
        head.addWidget(button("full", "Fullscreen (F)", self.full))
        root.addLayout(head)
        self.stage = Stage()
        root.addWidget(self.stage, 1)

        bar = QHBoxLayout()
        bar.setContentsMargins(16, 14, 16, 14)
        bar.setSpacing(12)
        nav = QFrame()
        nav.setObjectName("nav")
        row = QHBoxLayout(nav)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        modes = ["Original", "Split", "Corrected"]
        if stream.options.compare:
            modes.append("Pair")
        for name in modes:
            b = button(
                "split" if name == "Split" else None,
                name,
                lambda _, n=name: self.mode(n),
                name,
            )
            b.setCheckable(True)
            self.group.addButton(b)
            row.addWidget(b)
        self.mode("Pair" if stream.options.compare else "Split")
        bar.addWidget(nav)
        bar.addWidget(QLabel("Correction"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("Correction")
        self.slider.setRange(0, 100)
        self.slider.setMinimumWidth(90)
        self.percent = QLabel()
        self.percent.setFixedWidth(42)
        self.percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider.valueChanged.connect(self.adjust)
        self.slider.setValue(round(stream.strength * 100))
        self.adjust(self.slider.value())
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.percent)
        bar.addWidget(button("reset", "Reset to 85%", lambda: self.slider.setValue(85)))
        self.shot = button("camera", "Save corrected snapshot (S)", self.save)
        self.shot.setObjectName("shot")
        self.shot.setFixedSize(38, 38)
        self.shot.setEnabled(False)
        bar.addWidget(self.shot)
        root.addLayout(bar)
        for key, action in [
            ("F", self.full),
            ("M", self.mirror.click),
            ("S", self.save),
            ("Z", self.stage.inspect),
            ("Q", self.close),
            ("Esc", self.escape),
            ("B", self.cycle),
        ]:
            QShortcut(key, self, activated=action)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(16)

    def mode(self, name):
        self.stage.mode = name
        for btn in self.group.buttons():
            btn.setChecked(btn.text() == name)
        self.stage.update()

    def cycle(self):
        buttons = self.group.buttons()
        buttons[(buttons.index(self.group.checkedButton()) + 1) % len(buttons)].click()

    def toggle_mirror(self, enabled):
        self.stream.mirror = enabled
        self.stage.center = None
        self.stage.fraction = 1 - self.stage.fraction

    def switch(self):
        self.stage.pair = None
        self.stage.center = None
        self.shot.setEnabled(False)
        self.stage.status.setText("Connecting…")
        self.stage.update()
        self.stream.device = self.sources.currentData()

    def adjust(self, n):
        self.stream.strength = n / 100
        self.percent.setText(f"{n}%")

    def full(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def escape(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.close()

    def refresh(self):
        if self.stream.error or self.interrupted:
            self.close()
            return
        pair = self.stream.latest
        if (
            pair is not None
            and pair[0] == self.stream.device
            and self.stage.pair is not pair
        ):
            self.stage.present(pair)
            self.shot.setEnabled(True)

    def save(self):
        if self.stage.pair is None:
            return
        folder = (
            Path(
                QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
                or Path.home() / "Pictures"
            )
            / "Deglare"
        )
        path = folder / datetime.now().strftime("Deglare-%Y%m%d-%H%M%S-%f.png")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with destination(path) as temp:
                if not cv.imwrite(str(temp), self.stage.pair[2]):
                    raise OSError("Cannot save snapshot")
            self.setWindowTitle(f"Saved   ·   {path}")
            print(path, flush=True)
        except (OSError, cv.error) as exc:
            self.setWindowTitle(f"Snapshot failed   ·   {exc}")

    def closeEvent(self, event):
        self.timer.stop()
        self.stream.stop.set()
        super().closeEvent(event)


def launch(opts):
    device = camera_id(opts.device)
    cameras = devices()
    cameras.setdefault(device, "Camera")
    # OpenCV points Qt to its own Qt 5 plugins. Only override these during
    # Qt 6 startup, so subsequent OpenCV previews can still find their plugins.
    removed = {}
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in os.getenv(key, ""):
            removed[key] = os.environ.pop(key)
    try:
        app = QApplication.instance() or QApplication(["Deglare"])
    finally:
        os.environ.update(removed)
    stream = Stream(opts, device)
    window = Monitor(stream, cameras)

    def interrupt(*_):
        window.interrupted = True

    # An exception raised inside a Qt slot is printed and swallowed, so let the
    # refresh timer close the window instead of raising KeyboardInterrupt.
    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        window.show()
        stream.start()
        app.exec()
    finally:
        window.close()
        if stream.ident:
            stream.join(timeout=4)
        opts.strength = stream.strength
        opts.mirror = stream.mirror
        opts.device = str(stream.device)
        window.deleteLater()
        signal.signal(signal.SIGINT, previous)
    if stream.error:
        raise RuntimeError(stream.error)
