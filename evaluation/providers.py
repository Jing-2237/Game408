"""Encode callback payloads and decode model results."""
import base64
import io
import json
from importlib import import_module
from pathlib import Path

from models.gamehunter import read_context_image, strip_json_fence


class ProviderResponseError(RuntimeError):
    pass


class Request:
    def __init__(self, resolve=Path):
        self.resolve = resolve
        self.images = {}
        self.image_ids = {}

    def image(self, value, max_side=None):
        if value is None:
            return None
        source = value
        if isinstance(value, (str, Path)):
            path = Path(value)
            source = path if path.is_absolute() else Path(self.resolve(value)).resolve()
        key = (source if isinstance(source, Path) else id(source), max_side)
        if key not in self.image_ids:
            image = read_context_image(source, Path)
            if max_side and max(image.size) > max_side:
                image = image.copy()
                image.thumbnail((max_side, max_side))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            identifier = f"image_{len(self.images) + 1}"
            width, height = image.size
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            self.images[identifier] = {"width": width, "height": height, "media_type": "image/png",
                                       "data_url": f"data:image/png;base64,{encoded}"}
            self.image_ids[key] = identifier
        return self.image_ids[key]

    def messages(self, messages):
        result = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": "image", "image_id": self.image(block["image"], block.get("max_side"))}
                    if block["type"] == "image" else block.copy()
                    for block in content
                ]
            entry = {"role": message["role"], "content": content}
            if "tool_calls" in message:
                entry["tool_calls"] = message["tool_calls"]
            result.append(entry)
        return result

    def evidence(self, evidence):
        names = ("game", "stage", "goal", "state", "history", "memories", "memory_summary", "starting_context")
        return {key: evidence[key] for key in names if key in evidence} | {
            "frame": self.image(evidence.get("frame")),
            "frames": [self.image(frame) for frame in evidence.get("frames", [])],
            "memory_image": self.image(evidence.get("memory_image")),
        }

    def payload(self, inputs):
        return {"inputs": inputs, "images": self.images}


def response(operation, request, prompt, payload):
    try:
        raw = request(prompt, payload)
    except (OSError, TypeError, ValueError) as exc:
        raise ProviderResponseError(f"{operation} API failed: {exc}") from exc
    return strip_json_fence(raw) if isinstance(raw, str) else raw


def object_response(operation, request, prompt, payload):
    raw = response(operation, request, prompt, payload)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ProviderResponseError(f"{operation} response must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise ProviderResponseError(f"{operation} response must be a JSON object")
    return raw


def checkpoint_info(checkpoint):
    names = ("id", "game", "stage", "goal", "starting_context")
    return {key: checkpoint[key] for key in names if key in checkpoint}


def checkpoint_request(checkpoint):
    if "_root" not in checkpoint:
        return Request()

    from evaluation.rollout import resolve_asset

    return Request(lambda value: resolve_asset(checkpoint, value))


_CALLBACK_MODULES = {
    "grounder": "evaluation.desktop",
    "objective_checker": "evaluation.desktop",
    "judge": "evaluation.judge",
    "verify_teacher_action": "evaluation.judge",
    "action_evaluator": "evaluation.judge",
    "summarizer": "evaluation.memory",
    "agent_factory": "models.gamehunter",
    "ClosedAgent": "models.gamehunter",
}


def __getattr__(name):
    module_name = _CALLBACK_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    return getattr(import_module(module_name), name)
