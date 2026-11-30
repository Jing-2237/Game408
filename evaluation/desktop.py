"""Capture a Windows game window and execute coordinate actions."""
import argparse
import base64
import ctypes
import io
import json
import os
import socket
import struct
import time
from pathlib import Path

from PIL import Image, ImageChops

from evaluation.adapters import outcome_map
from evaluation.providers import ProviderResponseError, checkpoint_info, checkpoint_request, object_response


TARGET_KEYS = {
    "mouse_click": ("target",),
    "mouse_drag": ("source", "target"),
    "keyboard_input": ("target",),
    "mouse_scroll": ("target",),
    "key_press": (),
    "wait": (),
}


def capture_feedback(capture, completed_at, *, clock=time.perf_counter, sleep=time.sleep):
    """Sample at one-second intervals through the first unchanged pair or eighth frame."""
    frames = []
    deadline = completed_at + 1
    for _ in range(8):
        delay = deadline - clock()
        if delay > 0:
            sleep(delay)
        captured_at = clock()
        image = capture()
        previous = frames[-1][1] if frames else None
        frames.append((captured_at - completed_at, image))
        if previous is not None and previous.size == image.size and ImageChops.difference(previous, image).getbbox() is None:
            return frames, "stable"
        deadline = captured_at + 1
    return frames, "limit"


def validate_points(name, points, width, height):
    expected = TARGET_KEYS.get(name)
    if expected is None:
        raise ValueError(f"Unsupported desktop action {name!r}")
    if not isinstance(points, dict) or set(points) != set(expected):
        raise ValueError(f"Expected coordinate fields {expected} for {name}")
    for key, point in points.items():
        if not isinstance(point, (tuple, list)) or len(point) != 2 or any(type(v) is not int for v in point):
            raise ValueError(f"{key} must be an integer pixel pair [x, y]")
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{key} must be inside the captured {width}x{height} image")
    return points


GROUNDING_PROMPT = ""


def request_grounding(prompt, payload):
    raise NotImplementedError("Configure the desktop grounding API")


def grounder(frame, tool_call, checkpoint):
    name = tool_call["name"]
    targets = TARGET_KEYS.get(name)
    if targets == ():
        return {}
    if targets is None:
        raise ValueError(f"Unsupported desktop action {name!r}")
    if frame is None:
        raise ValueError("grounder requires a current frame")
    request = checkpoint_request(checkpoint)
    image_id = request.image(frame)
    image = request.images[image_id]
    payload = request.payload({"frame": image_id, "action": tool_call, "coordinate_fields": list(targets),
                               "checkpoint": checkpoint_info(checkpoint)})
    points = object_response("grounder", request_grounding, GROUNDING_PROMPT, payload)
    if points == {"unresolved": True} and points["unresolved"] is True:
        raise ValueError("Grounder could not identify the target")
    try:
        return validate_points(name, points, image["width"], image["height"])
    except ValueError as exc:
        raise ProviderResponseError(f"grounder returned invalid coordinates: {exc}") from exc


OBJECTIVE_PROMPT = ""


def request_objectives(prompt, payload):
    raise NotImplementedError("Configure the objective checking API")


def objective_checker(checkpoint, frame):
    request = checkpoint_request(checkpoint)
    goals = checkpoint.get("objective_goals", {"stage_goal": checkpoint["goal"]})
    achievements = checkpoint.get("achievement_goals", {})
    for field, values in (("objective_goals", goals), ("achievement_goals", achievements)):
        if not isinstance(values, dict) or any(not isinstance(name, str) or not name
                                               or not isinstance(text, str) or not text.strip()
                                               for name, text in values.items()):
            raise ValueError(f"{field} must map goal IDs to descriptions")
    if not goals:
        raise ValueError("objective_goals must contain a stage objective")
    payload = request.payload({"frame": request.image(frame), "checkpoint": checkpoint_info(checkpoint),
                               "objective_goals": goals, "achievement_goals": achievements})
    result = object_response("objective_checker", request_objectives, OBJECTIVE_PROMPT, payload)
    statuses = {"objectives": outcome_map(result.get("objectives")),
                "achievements": outcome_map(result.get("achievements", {}), allow_empty=True)}
    for field, expected in (("objectives", goals), ("achievements", achievements)):
        if set(statuses[field]) != set(expected):
            raise ValueError(f"objective_checker must return the configured {field} IDs")
    for field, kind in (("terminal", bool), ("stage", str), ("public_state", str)):
        value = result.get(field)
        if value is not None:
            if type(value) is not kind:
                raise ValueError(f"objective_checker {field} must be {kind.__name__}")
            statuses[field] = value
    return statuses


def write_unicode(text):
    from ctypes import wintypes

    class KeyboardInput(ctypes.Structure):
        _fields_ = [
            ("virtual_key", wintypes.WORD), ("scan", wintypes.WORD),
            ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t),
        ]

    class MouseInput(ctypes.Structure):
        _fields_ = [
            ("x", wintypes.LONG), ("y", wintypes.LONG), ("data", wintypes.DWORD),
            ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t),
        ]

    class EventPayload(ctypes.Union):
        _fields_ = [("keyboard", KeyboardInput), ("mouse", MouseInput)]

    class Input(ctypes.Structure):
        _fields_ = [("kind", wintypes.DWORD), ("payload", EventPayload)]

    units = [value for (value,) in struct.iter_unpack("<H", text.encode("utf-16-le"))]
    if not units:
        return
    key_event = 1
    unicode_flag = 0x0004
    key_up_flag = 0x0002
    events = (Input * (2 * len(units)))()
    for i, unit in enumerate(units):
        for j, flags in enumerate((unicode_flag, unicode_flag | key_up_flag)):
            events[2 * i + j].kind = key_event
            events[2 * i + j].payload.keyboard = KeyboardInput(0, unit, flags, 0, 0)
    send = ctypes.WinDLL("user32", use_last_error=True).SendInput
    send.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
    send.restype = wintypes.UINT
    sent = send(len(events), events, ctypes.sizeof(Input))
    if sent != len(events):
        raise OSError(ctypes.get_last_error(), f"SendInput delivered {sent} of {len(events)} Unicode input events")


class DesktopController:
    """Connect to an open game and capture its client area."""
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Run the desktop controller in a Windows desktop session")
        self.user32 = ctypes.windll.user32
        if hasattr(self.user32, "SetProcessDpiAwarenessContext"):
            self.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

        import pyautogui
        import pygetwindow

        self.gui, self.windows = pyautogui, pygetwindow
        self.window = None
        self.bounds = None

    def attach(self, title):
        windows = [w for w in self.windows.getAllWindows() if w.title.casefold() == title.casefold()]
        if len(windows) != 1:
            raise RuntimeError(f"Open one game window titled {title!r}")
        self.window = windows[0]
        if self.window.isMinimized:
            self.window.restore()
        if not self.window.isActive:
            self.window.activate()
        self.bounds = self._bounds()
        return self.capture()

    def _bounds(self):
        from ctypes import wintypes

        if self.window is None or not self.window.isActive:
            raise RuntimeError("The selected game window must be in the foreground")
        rect, origin = wintypes.RECT(), wintypes.POINT()
        handle = wintypes.HWND(self.window._hWnd)
        if not self.user32.GetClientRect(handle, ctypes.byref(rect)):
            raise RuntimeError("Could not read the game client area")
        if not self.user32.ClientToScreen(handle, ctypes.byref(origin)):
            raise RuntimeError("Could not locate the game client area")
        width, height = rect.right, rect.bottom
        screen_width, screen_height = self.gui.size()
        if (min(width, height) <= 0 or min(origin.x, origin.y) < 0
                or origin.x + width > screen_width or origin.y + height > screen_height):
            raise RuntimeError("Place the full game client area on the primary display")
        return origin.x, origin.y, width, height

    def verify_bounds(self):
        if self._bounds() != self.bounds:
            raise RuntimeError("The game window moved or resized. Attach again to refresh coordinates.")

    def capture(self):
        self.verify_bounds()
        return self.gui.screenshot(region=self.bounds).convert("RGB")

    def execute(self, call, points, drag_seconds, *, on_start=None):
        self.verify_bounds()
        left, top, width, height = self.bounds
        name, args = call["name"], call["arguments"]
        validate_points(name, points, width, height)

        def screen(key):
            x, y = points[key]
            return left + x, top + y

        started_at = time.perf_counter()
        if on_start is not None:
            on_start(started_at)
        if name == "mouse_click":
            self.gui.click(*screen("target"), _pause=False)
        elif name == "mouse_drag":
            seconds = float(drag_seconds)
            if not 0 < seconds <= 30:
                raise ValueError("Drag duration must be in (0, 30] seconds")
            self.gui.moveTo(*screen("source"), _pause=False)
            self.gui.dragTo(*screen("target"), duration=seconds, button="left", _pause=False)
        elif name == "keyboard_input":
            text = args["text"]
            text.encode("utf-16-le")
            self.gui.click(*screen("target"), _pause=False)
            self.verify_bounds()
            write_unicode(text)
            if args.get("submit"):
                self.gui.press("enter", _pause=False)
        elif name == "mouse_scroll":
            direction, magnitude = args["direction"], args["magnitude"]
            if direction not in ("up", "down") or magnitude not in ("small", "medium", "large"):
                raise ValueError("Scroll requires up/down and small/medium/large")
            distance = {"small": 1, "medium": 3, "large": 6}[magnitude]
            x, y = screen("target")
            self.gui.scroll(distance if direction == "up" else -distance, x=x, y=y, _pause=False)
        elif name == "key_press":
            key = args["key"].lower()
            if key not in self.gui.KEYBOARD_KEYS:
                raise ValueError(f"Unsupported keyboard key {key!r}")
            self.gui.press(key, _pause=False)
        elif name == "wait":
            seconds = args["duration_seconds"]
            if type(seconds) not in (int, float) or not 0 < seconds <= 30:
                raise ValueError("Wait duration must be in (0, 30] seconds")
            time.sleep(seconds)
        return started_at, time.perf_counter()

    def act(self, call, points, drag_seconds=0.35):
        started_at, completed_at = self.execute(call, points, drag_seconds)
        frames, stop = capture_feedback(self.capture, completed_at)
        return started_at, completed_at, frames, stop

    def close(self):
        self.window = None


def encode_frame(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def decode_frame(value):
    with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
        return image.convert("RGB")


def serve(controller, input_stream, output_stream):
    """Send action start, completion, and capture events for desktop requests."""
    def send(**event):
        print(json.dumps(event, ensure_ascii=True), file=output_stream, flush=True)

    try:
        for line in input_stream:
            try:
                request = json.loads(line)
                operation = request["op"]
                if operation == "attach":
                    send(frame=encode_frame(controller.attach(request["window"])))
                elif operation == "capture":
                    send(frame=encode_frame(controller.capture()))
                elif operation == "act":
                    _, completed_at = controller.execute(
                        request["call"], request["points"], request["drag_seconds"],
                        on_start=lambda stamp: send(event="executing", timestamp=stamp),
                    )
                    send(event="executed")
                    frames, stop = capture_feedback(controller.capture, completed_at)
                    send(frames=[[seconds, encode_frame(img)] for seconds, img in frames], stop=stop)
                else:
                    raise ValueError(f"Unknown desktop operation {operation!r}")
            except (KeyError, TypeError, ValueError) as exc:
                send(error=str(exc), kind="value")
            except (RuntimeError, OSError) as exc:
                send(error=str(exc), kind="runtime")
    finally:
        controller.close()


class DesktopConnection:
    """Connect a runner to a desktop controller on a loopback port."""
    def __init__(self, port):
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError("desktop_port must be an integer in [1, 65535]")
        self.connection = socket.create_connection(("127.0.0.1", port), timeout=90)
        self.receiver = self.connection.makefile("r", encoding="utf-8")
        self.sender = self.connection.makefile("w", encoding="utf-8")

    def _send(self, **request):
        print(json.dumps(request, ensure_ascii=True), file=self.sender, flush=True)

    def _read(self):
        line = self.receiver.readline()
        if not line:
            raise RuntimeError("The desktop controller disconnected")
        response = json.loads(line)
        if "error" in response:
            kind = ValueError if response["kind"] == "value" else RuntimeError
            raise kind(response["error"])
        return response

    def attach(self, title):
        self._send(op="attach", window=title)
        return decode_frame(self._read()["frame"])

    def capture(self):
        self._send(op="capture")
        return decode_frame(self._read()["frame"])

    def act(self, call, points, drag_seconds=0.35):
        self._send(op="act", call=call, points=points, drag_seconds=drag_seconds)
        event = self._read()
        if event.get("event") != "executing":
            raise RuntimeError("Expected action start from the desktop controller")
        started_at = time.perf_counter()
        self.action_source_timestamp = event["timestamp"]
        if self._read().get("event") != "executed":
            raise RuntimeError("Expected action completion from the desktop controller")
        completed_at = time.perf_counter()
        result = self._read()
        return started_at, completed_at, [(seconds, decode_frame(frame)) for seconds, frame in result["frames"]], result["stop"]

    def close(self):
        self.sender.close()
        self.receiver.close()
        self.connection.close()


def listen(controller, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", port))
        server.listen(1)
        print(f"Desktop controller listening on 127.0.0.1:{port}", flush=True)
        while True:
            connection, _ = server.accept()
            with connection, connection.makefile("r", encoding="utf-8") as receiver, \
                    connection.makefile("w", encoding="utf-8") as sender:
                try:
                    serve(controller, receiver, sender)
                except ConnectionError:
                    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", type=int, metavar="PORT", help="Serve a runner on a loopback port")
    parser.add_argument("--window", help="Exact title of the open game window")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/desktop"))
    parser.add_argument("--action", type=json.loads, help="Semantic action as JSON")
    parser.add_argument("--coordinates", type=json.loads, default={}, help="Client pixel coordinates as JSON")
    args = parser.parse_args(argv)
    if args.listen is not None and not 0 < args.listen < 65536:
        parser.error("--listen expects a port in [1, 65535]")
    if (args.listen is None) == (args.window is None):
        parser.error("Set either --window or --listen")
    controller = DesktopController()
    if args.listen is not None:
        listen(controller, args.listen)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pre_action = controller.attach(args.window)
    pre_action.save(args.output_dir / "initial.png")
    if args.action is not None:
        from evaluation.rollout import validate_call
        from training.dataset import action

        tools_path = Path(__file__).resolve().parents[1] / "configs" / "tools.json"
        call = validate_call(action(args.action), json.loads(tools_path.read_text(encoding="utf-8")))
        _, _, frames, stop = controller.act(call, args.coordinates)
        captures = []
        for index, (seconds, image) in enumerate(frames, 1):
            filename = f"frame-{index:02d}.png"
            image.save(args.output_dir / filename)
            captures.append({"seconds_after_action": seconds, "path": filename})
        (args.output_dir / "capture.json").write_text(
            json.dumps({"stop": stop, "frames": captures}, indent=2) + "\n", encoding="utf-8"
        )
    controller.close()


if __name__ == "__main__":
    main()
