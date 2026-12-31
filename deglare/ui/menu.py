import os
import shutil
import sys
from pathlib import Path

from prompt_toolkit import Application, prompt
from prompt_toolkit.application import get_app
from prompt_toolkit.completion import PathCompleter
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseButton, MouseEventType
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from ..cli import PRESETS as presets

themes = {
    "mint": ("#131719", "#e9efef", "#99a8ac", "#78e3c1", "#222e30"),
    "mono": ("#111112", "#f0f0f0", "#aaaab0", "#ffffff", "#303032"),
    "amber": ("#191714", "#f1ece2", "#b5ada1", "#ffc06a", "#322a20"),
}

logo = (Path(__file__).parents[1] / "data/filter.txt").read_text().splitlines()
config = (
    Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    / "deglare"
    / "theme"
)


def fit(s, width):
    s = "".join(c if c.isprintable() else "?" for c in str(s))
    if get_cwidth(s) > width:
        while s and get_cwidth(s) > width - 1:
            s = s[1:]
        s = "…" + s
    return s + " " * (width - get_cwidth(s))


class Panel:
    def __init__(self, devices, theme=None):
        self.devices = devices
        self.theme = theme or (
            config.read_text().strip() if config.exists() else "mono"
        )
        if self.theme not in themes:
            self.theme = "mono"
        self.mode = "live" if devices else "video"
        self.cursor = 0
        self.advanced = False
        self.values = {
            "device": next(iter(devices), None),
            "photo": "",
            "video": "",
            "out": "",
            "preset": "balanced",
            "strength": 85,
            "res": None,
            "fps": None,
            "track": "960x540",
            "rate": 15,
            "mirror": False,
            "compare": False,
            "preview": False,
            "monitor": True,
            "virtual": False,
        }
        self.message = ""
        self.hits = []
        self.slider = None
        self.dragging = False

    def rows(self):
        v = self.values
        rows = [
            (
                "mode",
                "Source",
                {"live": "Webcam", "photo": "Photo", "video": "Video"}[self.mode],
            )
        ]
        if self.mode == "live":
            rows.append(
                (
                    "device",
                    "Camera",
                    self.devices.get(v["device"], "No camera detected"),
                )
            )
        else:
            rows.extend(
                [
                    (self.mode, "Input", v[self.mode] or "Choose a file…"),
                    ("out", "Save as", v["out"] or "Next to input"),
                ]
            )
        rows.extend(
            [
                ("preset", "Profile", v["preset"].capitalize()),
                ("strength", "Correction", str(v["strength"]) + "%"),
                ("compare", "Side by side", "On" if v["compare"] else "Off"),
                (
                    "advanced",
                    "Advanced",
                    "Hide settings" if self.advanced else "Show settings",
                ),
            ]
        )
        if self.advanced:
            rows.append(("track", "Tracking size", v["track"]))
            if self.mode != "photo":
                rows.append(("rate", "Tracking FPS", str(v["rate"])))
            rows.append(("res", "Output size", v["res"] or "Original"))
            if self.mode != "photo":
                rows.append(("fps", "Output FPS", str(v["fps"] or "Original")))
            flags = [("mirror", "Mirror")]
            if self.mode == "live":
                flags += [("virtual", "Virtual camera"), ("monitor", "Preview")]
            else:
                flags.append(("preview", "Preview"))
            rows += [(k, s, "On" if v[k] else "Off") for k, s in flags]
        return rows

    def change(self, n):
        self.message = ""
        key = self.rows()[self.cursor][0]
        v = self.values
        opts = {
            "mode": ["live", "photo", "video"],
            "device": list(self.devices),
            "preset": list(presets),
            "res": [None, "640x480", "1280x720", "1920x1080", "3840x2160"],
            "fps": [None, 10, 15, 24, 25, 30, 50, 60],
            "track": ["480x270", "640x360", "960x540", "1280x720"],
            "rate": [5, 10, 15, 20, 24, 30, 60],
        }
        if key == "advanced":
            self.advanced = not self.advanced
            return
        if key in ("photo", "video", "out"):
            return key
        if key == "strength":
            v[key] = max(0, min(100, v[key] + n * 5))
        elif key in opts:
            choices = opts[key]
            if not choices:
                return
            cur = self.mode if key == "mode" else v[key]
            new = choices[
                ((choices.index(cur) if cur in choices else -1) + n) % len(choices)
            ]
            if key == "mode":
                self.mode = new
                v["out"] = ""
            else:
                v[key] = new
            if key == "preset":
                v["track"], v["rate"] = presets[new]
            if key in ("track", "rate"):
                v["preset"] = "custom"
        elif key == "monitor" and v[key] and not v["virtual"]:
            self.message = "Turn on Virtual camera before hiding the preview."
        else:
            v[key] = not v[key]
            if key == "virtual" and not v[key]:
                v["monitor"] = True

    def move(self, n):
        self.message = ""
        self.cursor = (self.cursor + n) % len(self.rows())

    def slide(self, x):
        start, steps = self.slider
        part = max(0, min(1, (x - start) / (steps - 1)))
        self.values["strength"] = round(part * 20) * 5

    def mouse(self, event):
        """Handle a click and return the same actions as the key bindings."""
        x, y = event.position.x, event.position.y
        kind = event.event_type
        if kind in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            self.move(-1 if kind == MouseEventType.SCROLL_UP else 1)
            return
        if kind == MouseEventType.MOUSE_MOVE:
            if self.dragging and event.button == MouseButton.LEFT:
                self.slide(x)
            else:
                self.dragging = False
            return
        if kind == MouseEventType.MOUSE_UP and self.dragging:
            self.dragging = False
            return
        if event.button not in (MouseButton.LEFT, MouseButton.UNKNOWN):
            return
        target = next(
            (a for row, l, r, a in self.hits if row == y and l <= x < r), None
        )
        if target is None:
            return
        if kind == MouseEventType.MOUSE_DOWN:
            if target == "slider":
                self.message = ""
                self.cursor = [row[0] for row in self.rows()].index("strength")
                self.dragging = True
                self.slide(x)
        elif isinstance(target, tuple):
            self.message = ""
            self.cursor, change = target
            return self.change(1) if change else None
        elif target == "edit":
            return self.change(1)
        elif target != "slider":
            return target

    def draw(self, width, height):
        self.hits = []
        self.slider = None
        if width < 32 or height < 8:
            return [("class:dim", "Resize to 32×8"[: max(0, width - 1)])]
        columns = width
        width = min(columns - 2, max(76, min(104, int(columns * 0.78))))
        margin = " " * ((columns - width) // 2)
        out = []
        hits = []

        def hit(start, end, action):
            row = sum(text == "\n" for _, text in out)
            hits.append((row, len(margin) + start, len(margin) + end, action))

        def line(*parts):
            out.append(("", margin))
            out.extend(("class:" + style if style else "", s) for style, s in parts)
            out.append(("", "\n"))

        def rule():
            line(("dim", "─" * width))

        tag = {"mint": "Mint", "mono": "Mono", "amber": "Amber"}[self.theme]
        if height >= 18 and width >= 50:
            line(("", " "))
            for idx, mark in enumerate(logo):
                if idx == 1:
                    hit(width - 9, width, "theme")
                label = ["", "Deglare", "Reduce glare on glasses", ""][idx]
                line(
                    ("accent", "   " + mark + "    "),
                    ("accent" if idx == 1 else "dim", fit(label, width - 28)),
                    ("dim", tag.rjust(9) if idx == 1 else ""),
                )
            line(("", " "))
        else:
            line(("accent", "  Deglare   "), ("dim", tag))
        rule()
        rows = self.rows()
        space = max(1, height - (12 if height >= 18 and width >= 50 else 7))
        start = max(0, min(self.cursor - min(3, space - 1), len(rows) - space))
        for i, (k, label, val) in enumerate(rows[start : start + space], start):
            active = self.cursor == i
            role = "sel" if active else ""
            left = 20 if width >= 52 else 18
            hit(0, left, (i, False))
            if k == "strength" and width >= 48:
                steps = min(20, width - left - 10)
                filled = round(self.values[k] * steps / 100)
                hit(left, left + steps, "slider")
                self.slider = len(margin) + left, steps
                val = (
                    ("▮" if self.theme == "amber" else "━") * filled
                    + "·" * (steps - filled)
                    + "  "
                    + val
                )
            else:
                hit(left, width, (i, True))
            line(
                (role, (" › " if active else "   ") + fit(label, left - 3)),
                (
                    "focus" if active else "accent" if k == "strength" else "dim",
                    fit(val, width - left - 3),
                ),
                (role, " ‹ " if active else "   "),
            )
        rule()
        key = rows[self.cursor][0]
        hint = self.message or (
            "No camera found. Press r to refresh."
            if self.mode == "live" and not self.devices
            else {
                "mode": "Choose webcam, video or photo with left and right.",
                "device": "Use left and right to switch cameras. Press r to refresh.",
                "out": "Enter a new path or leave blank for automatic naming.",
                "preset": "Tracking at up to "
                + self.values["track"]
                + (
                    ""
                    if self.mode == "photo"
                    else "  /  " + str(self.values["rate"]) + " fps"
                ),
                "strength": "Left and right adjust correction in steps of 5%.",
                "compare": "Original left, corrected right. Doubles output width.",
                "advanced": "Tracking, output, mirror and preview settings.",
                "virtual": "Call apps see it as Deglare. Requires v4l2loopback.",
                "monitor": "Off sends only to the virtual camera. Ctrl+C stops it.",
            }.get(
                key,
                "Press Enter to edit. Use Tab to complete a file path."
                if key in ("photo", "video")
                else "Use left and right to change the value.",
            )
        )
        line(("dim", fit("  " + hint, width)))
        if height >= 18:
            line(("", " "))
        video = self.mode == "video"
        start = ("F5 Start", "run")
        frame, clip = ("p Frame", "frame"), ("v Clip", "clip")
        sample = [frame, clip] if video else []
        end = ("q Quit", "quit")
        for gap, controls in [
            (3, [start, *sample, ("Enter Edit", "edit"), ("t Theme", "theme"), end]),
            (2, [start, *sample, end]),
            (2, [start, *([("p/v Sample", None)] if video else []), end]),
        ]:
            text = "  "
            zones = []
            for label, action in controls:
                zones.append((len(text), len(text) + len(label), action))
                text += label + " " * gap
            if len(text.rstrip()) <= width:
                break
        for left, right, action in zones:
            hit(left, right, action)
        line(("accent", text[:width].ljust(width)))
        padding = max(0, (height - sum(text == "\n" for _, text in out)) // 2)
        self.hits = [(row + padding, *rest) for row, *rest in hits]
        # The final empty line keeps clicks below the menu off the last controls.
        return [("", "\n" * padding)] + out


class Menu(FormattedTextControl):
    def __init__(self, panel):
        super().__init__(
            lambda: panel.draw(*shutil.get_terminal_size()),
            focusable=True,
            show_cursor=False,
        )
        self.panel = panel

    def mouse_handler(self, mouse_event):
        result = self.panel.mouse(mouse_event)
        if result:
            get_app().exit(result=result)


def screen(panel):
    keys = KeyBindings()

    def bind(key, func):
        @keys.add(key)
        def action(e):
            result = func()
            if result:
                e.app.exit(result=result)

    for key, n in [("up", -1), ("down", 1), ("s-tab", -1), ("tab", 1)]:
        bind(key, lambda n=n: panel.move(n))
    for key, n in [("left", -1), ("right", 1), ("enter", 1), (" ", 1)]:
        bind(key, lambda n=n: panel.change(n))
    for k in ("q", "c-c", "escape"):
        bind(k, lambda: "quit")
    for k, action in [("f5", "run"), ("c-r", "run"), ("t", "theme"), ("r", "refresh")]:
        bind(k, lambda action=action: action)
    if panel.mode == "video":
        for key in ("p", "P"):
            bind(key, lambda: "frame")
        for key in ("v", "V"):
            bind(key, lambda: "clip")
    _, fg, dim, accent, hi = themes[panel.theme]
    style = Style.from_dict(
        {
            "": fg,
            "dim": dim,
            "accent": accent + " bold",
            "sel": "bg:" + hi + " " + accent,
            "focus": "bg:" + hi + " " + fg + " bold",
        }
    )
    return Application(
        layout=Layout(Window(Menu(panel), always_hide_cursor=True)),
        style=style,
        key_bindings=keys,
        full_screen=True,
        mouse_support=True,
        color_depth=ColorDepth.TRUE_COLOR,
    ).run()


def arguments(panel, sampling=False):
    mode = panel.mode
    v = panel.values
    args = [mode]
    if mode == "live":
        if v["device"] is None:
            raise ValueError("No camera detected. Press r to refresh.")
        args += ["--device", str(v["device"])]
        if v["virtual"]:
            args.append("--virtual")
            if not v["monitor"]:
                args.append("--no-preview")
    else:
        if not v[mode]:
            raise ValueError("Select an input file first.")
        args.append(v[mode])
        if v["out"] and not sampling:
            args += ["-o", v["out"]]
        if v["preview"] and not sampling:
            args.append("--preview")
    args += ["--strength", str(v["strength"] / 100), "--process-resolution", v["track"]]
    if mode != "photo":
        args += ["--process-fps", str(v["rate"])]
        if v["fps"]:
            args += ["--fps", str(v["fps"])]
    if v["res"]:
        args += ["--resolution", v["res"]]
    for flag in ("mirror", "compare"):
        if v[flag]:
            args.append("--" + flag)
    return args


def interactive(run):
    from ..camera import devices

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("Interactive mode needs a terminal. Try deglare --help.")
    panel = Panel(devices())
    start, length = "00:00", "5"
    while True:
        try:
            action = screen(panel)
            if action == "quit":
                return
            if action == "theme":
                names = list(themes)
                panel.theme = names[(names.index(panel.theme) + 1) % len(names)]
                config.parent.mkdir(parents=True, exist_ok=True)
                config.write_text(panel.theme + "\n")
            elif action == "refresh":
                panel.devices = devices()
                if panel.values["device"] not in panel.devices:
                    panel.values["device"] = next(iter(panel.devices), None)
                panel.message = f"Found {len(panel.devices)} capture devices."
            elif action in ("frame", "clip"):
                if not panel.values["video"]:
                    panel.values["video"] = (
                        prompt(
                            "Video path  ",
                            completer=PathCompleter(expanduser=True),
                            complete_while_typing=False,
                        )
                        .strip()
                        .strip('"')
                        .strip("'")
                    )
                args = arguments(panel, sampling=True)
                start = (
                    prompt(f"Start in seconds or MM:SS [{start}]  ").strip() or start
                )
                args += ["--sample", start]
                if action == "clip":
                    length = (
                        prompt(f"Clip length in seconds [{length}]  ").strip() or length
                    )
                    args += ["--duration", length]
                try:
                    result = run(args)
                except SystemExit:
                    panel.message = "Check the start time and clip length."
                    continue
                panel.values["strength"] = round(result.strength * 100)
                panel.message = (
                    "Saved " + str(result.path)
                    if result.path
                    else "Sample closed. Press F5 to process the full video."
                )
            elif action == "run":
                args = arguments(panel)
                print("Deglare   /   " + panel.mode + "   ·   Ctrl+C to stop")
                dest = run(args)
                panel.message = "Saved " + str(dest) if dest else "Camera stopped."
            else:
                value = prompt(
                    "Save as  " if action == "out" else "Input  ",
                    default=panel.values[action],
                    completer=PathCompleter(expanduser=True),
                    complete_while_typing=False,
                )
                panel.values[action] = value.strip().strip('"').strip("'")
                panel.message = ""
        except (KeyboardInterrupt, EOFError):
            panel.message = "Cancelled."
        except Exception as exc:  # noqa: BLE001 - keep the terminal interactive on backend failures
            panel.message = str(exc)
