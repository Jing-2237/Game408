"""Read native-tool multimodal conversations from local or Hub JSONL files."""
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def safe_relative(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty relative asset path")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in value or chr(92) in value:
        raise ValueError(f"Expected a portable relative asset path: {value!r}")
    return path.as_posix()


class DatasetSource:
    def __init__(self, source, revision=None, subdir=None):
        self.source = source
        self.revision = revision
        self.root = Path(source).expanduser()
        if not self.root.exists() and (Path(source).is_absolute() or source.startswith(".")):
            raise FileNotFoundError(source)
        self.local = self.root.exists()
        self.prefix = (safe_relative(subdir) if subdir else "") if subdir is not None else (
            "sft" if not self.local or (self.root / "sft").is_dir() else ""
        )

    def file(self, name):
        name = safe_relative(name)
        if self.local:
            path = self.root / self.prefix / name if self.root.is_dir() else self.root.parent / name
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        from huggingface_hub import hf_hub_download

        filename = f"{self.prefix}/{name}" if self.prefix else name
        path = Path(hf_hub_download(self.source, filename, repo_type="dataset", revision=self.revision))
        if match := re.search(r"(?:^|[/\\])snapshots[/\\]([0-9a-f]{40})(?:[/\\]|$)", str(path)):
            self.revision = match[1]
        return path

    def rows(self, split):
        path = self.root if self.local and self.root.is_file() else self.file(f"{split}.jsonl")
        yield from read_jsonl(path)


def json_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def action(value):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict) and "function" in value:
        value = value["function"]
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError(f"Invalid tool call: {value!r}")
    args = value.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return {"name": value["name"], "arguments": args}


@dataclass
class Decision:
    sample_id: str
    context: list
    tools: list
    target: dict
    weights: tuple
    game: str
    stage: str
    horizon: str

    @property
    def reference(self):
        calls = self.target.get("tool_calls", [])
        if len(calls) > 1:
            raise ValueError(f"Offline evaluation expects one tool call in {self.sample_id!r}")
        return action(calls[0]) if calls else None


def _normal_messages(row):
    messages = []
    images = iter(row.get("images") or [])
    for raw in row["messages"]:
        role = raw["role"]
        content = raw.get("content", "")
        weight = float(raw.get("loss_scale", 1)) if raw.get("loss", role in ("assistant", "tool_call", "function_call")) else 0.0
        if not 0 <= weight < float("inf"):
            raise ValueError("loss_scale must be finite and nonnegative")
        if role in ("tool_call", "function_call"):
            if not messages or messages[-1][0]["role"] != "assistant":
                messages.append(({"role": "assistant", "content": ""}, [0.0, 0.0]))
            messages[-1][0].setdefault("tool_calls", []).append({"type": "function", "function": action(content)})
            messages[-1][1][1] = weight
            continue
        if isinstance(content, str) and "<image>" in content and role in ("user", "tool", "tool_response"):
            parts = content.split("<image>")
            blocks = []
            for i, part in enumerate(parts):
                if i:
                    path = next(images, None)
                    if path is None:
                        raise ValueError("More image placeholders than image paths")
                    blocks.append({"type": "image", "image": path})
                if part:
                    blocks.append({"type": "text", "text": part})
            content = blocks
        elif not isinstance(content, (list, str)):
            content = json_text(content) if content is not None else ""
        role = {"tool_response": "tool", "function": "tool"}.get(role, role)
        msg = {"role": role, "content": content}
        if raw.get("tool_calls"):
            msg["tool_calls"] = [{"type": "function", "function": action(x)} for x in raw["tool_calls"]]
        messages.append((msg, [weight, weight if msg.get("tool_calls") else 0.0]))
    remaining = list(images)
    if remaining:
        if any(isinstance(msg["content"], list) for msg, _ in messages):
            raise ValueError("Unused images alongside explicit multimodal messages")
        user = next((msg for msg, _ in reversed(messages) if msg["role"] == "user"), None)
        if user is None:
            raise ValueError("Image record has no user message")
        user["content"] = [{"type": "image", "image": p} for p in remaining] + [
            {"type": "text", "text": user["content"]}
        ]
    return messages


def decisions(row):
    tools = row.get("tools") or []
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list):
        raise ValueError("tools must be a list of function schemas")
    metadata = row.get("metadata") or {}
    sample_id = str(row.get("sample_id", row.get("id", "row")))
    game = str(metadata.get("game_id") or row.get("game_id") or row.get("game") or "")
    stage = str(metadata.get("stage_id") or row.get("stage_id") or row.get("checkpoint_id") or "")
    horizon = str(metadata.get("horizon") or row.get("horizon") or "")
    context = []
    for index, (message, weights) in enumerate(_normal_messages(row)):
        if message["role"] == "assistant" and any(weights):
            if not any(x["role"] == "user" for x in context):
                raise ValueError(f"{sample_id}: no user context before assistant decision")
            yield Decision(f"{sample_id}::{index}", context.copy(), tools, message, tuple(weights),
                           game, stage, horizon)
        context.append(message)


def load_training_split(manifest_path, split, *, revision=None, subdir=None, limit=None,
                        game=None, stage=None):
    source = DatasetSource(manifest_path, revision, subdir)
    examples = []
    for row in source.rows(split):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object in split {split!r}")
        try:
            for item in decisions(row):
                if (game is None or item.game == game) and (stage is None or item.stage == stage):
                    examples.append(item)
                    if limit is not None and len(examples) >= limit:
                        return source, examples
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid record {row.get('sample_id', row.get('id', '?'))}: {exc}") from exc
    if not examples:
        raise ValueError(f"No supervised decisions found for split {split!r}")
    return source, examples
