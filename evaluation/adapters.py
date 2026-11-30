"""Game environments and semantic action execution."""
import importlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

from training.dataset import action


def load_callable(spec):
    module, separator, name = spec.partition(":")
    if not separator:
        raise ValueError(f"Use module:function for a callback, got {spec!r}")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"Callback {spec!r} is not callable")
    return function


def build_environment(config):
    kind = config.get("type", "desktop")
    if kind == "graph":
        return GraphEnvironment()
    if kind in ("desktop", "desktop_bridge"):
        return DesktopEnvironment(config)
    return load_callable(kind)(config)


@contextmanager
def managed_environment(config):
    environment = build_environment(config)
    try:
        yield environment
    finally:
        close = getattr(environment, "close", None)
        if close is not None:
            close()


def resolve_file(root, path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else Path(root) / path


def outcome_map(values, *, allow_empty=False):
    if (not isinstance(values, dict) or (not allow_empty and not values)
            or any(not isinstance(name, str) or not name or type(done) is not bool
                   for name, done in values.items())):
        raise ValueError("Objective status must be a nonempty name-to-boolean object")
    return values


class GraphEnvironment:
    def reset(self, checkpoint):
        self.spec = checkpoint
        self.states = checkpoint["states"]
        self.key = checkpoint["start"]
        return self.observe()

    def observe(self):
        state = self.states[self.key]
        return {"frame": state.get("frame"), "state": state.get("observation", ""),
                "stage": state.get("stage", self.spec.get("stage", ""))}

    def step(self, call, observation):
        for edge in self.states[self.key].get("edges", []):
            if action(edge["action"]) == call:
                self.key = edge["next"]
                return {"feedback": edge.get("feedback", ""), "effective": edge.get("effective", True)}
        return {"feedback": "No observed effect.", "effective": False}

    def objectives(self):
        return outcome_map(self.states[self.key]["objectives"])

    def achievements(self):
        return self.states[self.key].get("achievements", {})

    def done(self):
        terminal = self.states[self.key].get("terminal")
        return all(self.objectives().values()) if terminal is None else terminal


class DesktopEnvironment:
    """Run an open desktop game with semantic grounding and frame feedback."""

    def __init__(self, config):
        self.config = config
        self.ground = load_callable(config["grounder"]) if config.get("grounder") else None
        self.check = load_callable(config["objective_checker"]) if config.get("objective_checker") else None
        if self.check is None:
            raise ValueError("Desktop evaluation and training require objective_checker")
        script = config.get("scripted_segment")
        self.script = load_callable(script) if script else None
        self.controller = None
        self.initialized_games = set()

    def reset(self, checkpoint):
        from evaluation.desktop import DesktopConnection, DesktopController

        profile = self.config | self.config.get("games", {}).get(checkpoint["game"], {})
        command = profile.get("restore_command")
        if checkpoint["game"] in self.initialized_games and not command:
            raise ValueError("Set restore_command for consecutive checkpoints on one desktop")
        if command:
            save = checkpoint.get("save")
            root = checkpoint["_root"]
            if save:
                save = root.file(save) if hasattr(root, "file") else resolve_file(root, save)
            substitutions = {"checkpoint": checkpoint["id"], "save": str(save) if save else ""}
            argv = [part.format_map(substitutions) for part in command]
            subprocess.run(argv, cwd=profile.get("cwd"), check=True, timeout=profile.get("restore_timeout", 120))
        self.close()
        title = profile.get("window_title") or checkpoint.get("window_title")
        if not title:
            raise ValueError("Set the window_title of the open game")
        self.profile, self.spec = profile, checkpoint
        self.achievement_status = {}
        if self.config.get("type", "desktop") == "desktop_bridge":
            self.controller = DesktopConnection(profile.get("desktop_port"))
        else:
            self.controller = DesktopController()
        try:
            observation = self._observe_frames([self.controller.attach(title)])
            self.initialized_games.add(checkpoint["game"])
            return observation
        except BaseException:
            self.close()
            raise

    def _observe_frames(self, images):
        frame = images[-1]
        status = self.check(self.spec, frame)
        self.status = outcome_map(status["objectives"])
        achievements = outcome_map(status.get("achievements", {}), allow_empty=True)
        for name, completed in achievements.items():
            self.achievement_status[name] = self.achievement_status.get(name, False) or completed
        self.terminal = status.get("terminal", all(self.status.values()))
        if type(self.terminal) is not bool:
            raise ValueError("terminal must be boolean")
        self.snapshot = {"frame": frame, "frames": images, "state": status.get("public_state", ""),
                         "stage": status.get("stage", self.spec.get("stage", "")),
                         "policy_image_max_side": self.profile.get("policy_image_max_side", 1024)}
        return self.snapshot

    def observe(self):
        return self.snapshot.copy()

    def advance_scripted(self, observation):
        if self.script and self.script(self, self.spec, observation):
            return self._observe_frames([self.controller.capture()])
        return None

    def objectives(self):
        return self.status

    def achievements(self):
        return self.achievement_status

    def done(self):
        return self.terminal

    def step(self, call, observation):
        from PIL import ImageChops

        from evaluation.desktop import TARGET_KEYS, validate_points

        frame = observation["frame"]
        name, args = call["name"], call["arguments"]
        keys = TARGET_KEYS.get(name)
        if keys is None:
            raise ValueError(f"Unsupported desktop action {name!r}")
        points = {}
        if keys and self.ground:
            points = self.ground(frame, call, self.spec)
        elif keys:
            targets = self.spec.get("targets", {})
            if any(args[key] not in targets for key in keys):
                raise RuntimeError("Configure a grounder or coordinates for the requested targets")
            points = {key: targets[args[key]] for key in keys}
        validate_points(name, points, *frame.size)
        started_at, completed_at, captures, stop = self.controller.act(call, points, self.profile.get("drag_seconds", 0.35))
        try:
            self._observe_frames([image for _, image in captures])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Objective checker returned an invalid post-action state") from exc
        last_frame = captures[-1][1]
        changed = last_frame.size != frame.size or ImageChops.difference(frame, last_frame).getbbox() is not None
        feedback = "Final view changed." if changed else "Final view unchanged."
        return {"feedback": feedback, "action_started_at": started_at, "action_completed_at": completed_at,
                "captures": captures,
                "action_source_timestamp": getattr(self.controller, "action_source_timestamp", None),
                "coordinates": points, "capture_stop": stop}

    def close(self):
        if self.controller is not None:
            self.controller.close()
            self.controller = None
