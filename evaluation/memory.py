"""Maintain episode history, relevant events, and compact memory summaries."""
import io
import json
import re
from copy import deepcopy

from evaluation.adapters import load_callable
from evaluation.providers import Request, object_response


SUMMARY_GROUPS = {"episodic": 6, "working": 3, "tools": 3}


def memory_text(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def terms(text):
    words = set()
    for token in re.findall(r"[\u3400-\u9fff]+|[^\W_]+", text.casefold()):
        if re.fullmatch(r"[\u3400-\u9fff]+", token):
            words.update(token[index:index + 2] for index in range(max(1, len(token) - 1)))
        else:
            words.add(token)
    return words


def frame_reference(frame):
    if hasattr(frame, "save"):
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
        return buffer.getvalue()
    return frame


def bounded(value, limit=320):
    return value[:limit] if isinstance(value, str) else value


SUMMARY_PROMPT = ""


def request_summary(prompt, payload):
    raise NotImplementedError("Configure the memory summarization API")


def summarizer(inputs):
    return object_response("summarizer", request_summary, SUMMARY_PROMPT, Request().payload(inputs))


class EpisodeMemory:
    def __init__(self, checkpoint, config=None):
        config = (config or {}) | (checkpoint.get("memory") or {})
        self.game, self.episode = checkpoint["game"], checkpoint["id"]
        self.goal = checkpoint["goal"]
        self.recent_steps = config.get("recent_steps", checkpoint.get("history_steps", 8))
        self.recall_events = config.get("recall_events", 4)
        self.fold_steps = config.get("fold_steps", 16)
        for value, name, low, high in (
            (self.recent_steps, "recent_steps", 1, 64),
            (self.recall_events, "recall_events", 0, 8),
            (self.fold_steps, "fold_steps", 1, 64),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"memory.{name} must be an integer in [{low}, {high}]")
        self.summarize = load_callable(config["summarizer"]) if config.get("summarizer") else None
        self.summary = {}
        self.folded = 0
        self.events = []
        self.returned = set()
        self.explicit = []

    def __len__(self):
        return len(self.events)

    @staticmethod
    def _view(event, *, recalled=False):
        details = event["details"]
        limits = {"stage": 64, "state": 144, "reasoning": 180, "action": 0, "feedback": 160, "next_state": 144}
        content = {name: bounded(details[name], limit) for name, limit in limits.items()}
        if content["action"] is not None:
            call = content["action"]
            content["action"] = {"name": call["name"],
                                 "arguments": {k: bounded(v, 180) for k, v in call["arguments"].items()}}
        return {"event_id" if recalled else "id": event["id"], "text": memory_text(content)}

    def append(self, details, frame):
        event_id = str(len(self.events) + 1)
        search_fields = {key: details[key] for key in ("stage", "state", "action", "feedback", "next_state")}
        self.events.append({"id": event_id, "details": deepcopy(details),
                            "frame": frame_reference(frame), "terms": terms(memory_text(search_fields))})

    def _recall(self, query, events, count, *, include_unmatched=False):
        if not count:
            return []
        query_terms = terms(query)
        ranked = [(len(query_terms & event["terms"]), int(event["id"]), event) for event in events]
        selected = [entry for entry in ranked if entry[0] or include_unmatched]
        return [self._view(event, recalled=True)
                for _, _, event in sorted(selected, reverse=True)[:count]]

    def _fold(self, state, stage, older_count):
        while self.summarize and older_count - self.folded >= self.fold_steps:
            end = self.folded + self.fold_steps
            result = self.summarize({
                "goal": self.goal, "stage": stage, "current_state": bounded(state, 800),
                "previous_summary": deepcopy(self.summary),
                "events": [self._view(event) for event in self.events[self.folded:end]],
            })
            if not isinstance(result, dict) or any(key not in SUMMARY_GROUPS for key in result):
                raise ValueError("Memory summary uses episodic, working, and tools")
            summary = {}
            for section, max_cards in SUMMARY_GROUPS.items():
                cards = result.get(section, [])
                if not isinstance(cards, list):
                    raise ValueError(f"Memory summary {section} must be a list")
                summary[section] = []
                for card in cards[:max_cards]:
                    if not isinstance(card, dict) or not isinstance(card.get("text"), str):
                        raise ValueError("Memory summary cards require text")
                    ids = card.get("event_ids")
                    if not isinstance(ids, list) or not ids or any(
                        type(value) not in (str, int) or not str(value).isascii() or not str(value).isdigit()
                        or not 1 <= int(value) <= end for value in ids
                    ):
                        raise ValueError("Memory summary cards require archived event IDs")
                    summary[section].append({"event_ids": list(dict.fromkeys(str(i) for i in ids))[:8],
                                             "text": bounded(card["text"], 280)})
            self.summary = summary
            self.folded = end

    def context(self, state, stage):
        older_count = max(0, len(self.events) - self.recent_steps)
        self._fold(state, stage, older_count)
        recent = [self._view(event) for event in self.events[older_count:]]
        query = memory_text([self.goal, stage, state, [event["text"] for event in recent[-2:]]])
        older = self._recall(query, self.events[:older_count], self.recall_events, include_unmatched=True)
        recalled = list({event["event_id"]: event for event in [*self.explicit, *older]}.values())[:8]
        self.returned.update(event["event_id"] for event in recalled)
        return recent, recalled, deepcopy(self.summary)

    def search(self, query, filters, count):
        valid = filters.get("game_id", self.game) == self.game and filters.get("episode_id", self.episode) == self.episode
        events = [event for event in self.events
                  if "has_image" not in filters or filters["has_image"] == (event["frame"] is not None)] if valid else []
        self.explicit = self._recall(query, events, min(8, count))
        self.returned.update(event["event_id"] for event in self.explicit)
        return self.explicit

    def image(self, event_id):
        if event_id not in self.returned:
            return None
        index = int(event_id) - 1
        frame = self.events[index]["frame"]
        if isinstance(frame, bytes):
            from PIL import Image

            with Image.open(io.BytesIO(frame)) as image:
                return image.convert("RGB")
        return frame
