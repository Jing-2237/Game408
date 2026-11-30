"""Run a checkpoint and preserve the pre-action evidence of every decision."""
import json
import time
from copy import deepcopy
from pathlib import Path

from evaluation.adapters import outcome_map, resolve_file
from evaluation.judge import CRITERIA, score_decision
from evaluation.memory import EpisodeMemory, memory_text
from models.gamehunter import parse_output, read_context_image

SYSTEM_PROMPT = (
    "You are a game-playing agent. Use only the current observation, earlier events and tool results. "
    "Do not assume your action worked before seeing its result. Use semantic targets and no coordinates. "
    "First return concise JSON with goal, evidence, uncertainty, reasoning and decision. "
    "Then make one native tool call."
)


def validate_call(call, tools):
    from jsonschema import Draft202012Validator

    if tools:
        schema = next((x["function"].get("parameters", {}) for x in tools
                       if x["function"]["name"] == call["name"]), None)
        if schema is None:
            raise ValueError(f"Unknown tool: {call['name']}")
        error = next(Draft202012Validator(schema).iter_errors(call["arguments"]), None)
        if error:
            raise ValueError(error.message)
    return call


def tool_list(value):
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list) or not value:
        raise ValueError("A native tool schema list is required for interactive checkpoints")
    return value


def resolve_asset(checkpoint, value):
    if Path(value).is_absolute():
        return Path(value)
    root = checkpoint["_root"]
    if hasattr(root, "file"):
        return root.file(value)
    return resolve_file(root, value)


class Episode:
    def __init__(self, environment, checkpoint, judge=None, artifact_dir=None, memory_config=None, *,
                 require_judge_evidence=False):
        self.environment, self.checkpoint, self.judge = environment, checkpoint, judge
        self.require_judge_evidence = require_judge_evidence
        observation, _ = self._after_scripted(environment.reset(checkpoint))
        self._set_observation(observation)
        self.tools = tool_list(checkpoint["tools"])
        self.memory = EpisodeMemory(checkpoint, memory_config)
        self.frame_files = {}
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def _after_scripted(self, observation):
        advance = getattr(self.environment, "advance_scripted", None)
        progressed = False
        while advance is not None and not self.environment.done():
            updated = advance(observation)
            if updated is None:
                break
            observation = updated
            progressed = True
        return observation, progressed

    def _snapshot_frame(self, value, cache):
        if value is None:
            return None
        source = self.resolve(value) if isinstance(value, (str, Path)) else value
        key = source if isinstance(source, Path) else id(source)
        if key not in cache:
            cache[key] = read_context_image(source, Path).copy()
        return cache[key]

    def _set_observation(self, observation, cache=None):
        self.observation = observation
        cache = {} if cache is None else cache
        self.current_view = observation.copy()
        self.current_view["state"] = deepcopy(observation.get("state", ""))
        for field in ("frame", "memory_image"):
            self.current_view[field] = self._snapshot_frame(observation.get(field), cache)
        self.current_view["frames"] = [self._snapshot_frame(frame, cache)
                                       for frame in observation.get("frames") or []]
        if self.current_view["frame"] is None and self.current_view["frames"]:
            self.current_view["frame"] = self.current_view["frames"][-1]

    def resolve(self, value):
        return resolve_asset(self.checkpoint, value)

    def build_context(self):
        obs = self.current_view
        frame = obs.get("frame")
        stage = obs.get("stage")
        if stage is None or stage == "":
            stage = self.checkpoint.get("stage", "")
        recent, recalled, summary = self.memory.context(obs.get("state", ""), stage)
        text = (f"Game: {self.checkpoint['game']}\nCurrent stage: {stage}\n"
                f"Task goal: {self.checkpoint['goal']}\nCurrent state: {obs.get('state', '')}\n"
                f"Recent events: {memory_text(recent)}\nRetrieved memories: {memory_text(recalled)}")
        starting_context = self.checkpoint.get("starting_context")
        if starting_context:
            text += f"\nCheckpoint context: {starting_context}"
        if summary:
            text += f"\nMemory summary: {memory_text(summary)}"
        frames = list(obs.get("frames") or [])
        if frame is not None and (not frames or (frames[-1] is not frame and frames[-1] != frame)):
            frames.append(frame)
        if frame is None and frames:
            frame = frames[-1]
        blocks = []
        max_side = obs.get("policy_image_max_side")

        def image_block(value, **fields):
            if max_side and hasattr(value, "thumbnail") and max(value.size) > max_side:
                value = value.copy()
                value.thumbnail((max_side, max_side))
            return {"type": "image", "image": value, "max_side": max_side, **fields}

        if len(frames) > 1:
            blocks.append({"type": "text", "text": "Earlier game frames in chronological order:",
                           "feedback_frame": True})
            blocks.extend(image_block(value, feedback_frame=True) for value in frames[:-1])
        if frame is not None:
            blocks.append({"type": "text", "text": "Current game frame:"})
            blocks.append(image_block(frame))
        any_image = obs.get("memory_image")
        if any_image is not None:
            blocks.append({"type": "text", "text": "Retrieved memory frame:"})
            blocks.append(image_block(any_image))
        blocks.append({"type": "text", "text": text})
        context = [
            {"role": "system", "content": self.checkpoint.get("system_prompt", SYSTEM_PROMPT)},
            {"role": "user", "content": blocks},
        ]
        return context, {
            "frame": frame, "frames": frames, "memory_image": any_image, "game": self.checkpoint["game"],
            "stage": stage, "goal": self.checkpoint["goal"], "state": obs.get("state", ""),
            "history": recent, "memories": recalled, "memory_summary": summary,
            "starting_context": starting_context,
        }

    def _memory(self, call):
        args = call["arguments"]
        if call["name"] == "memory_search":
            matches = self.memory.search(args["query"], args.get("filters", {}), args.get("top_k", 8))
            return {"feedback": memory_text(matches)}
        event_id = str(args["event_id"])
        frame = self.memory.image(event_id)
        if frame is None:
            return {"feedback": "No available image for that memory ID.", "effective": False}
        return {"feedback": f"Image from {event_id}.", "memory_image": frame}

    def apply(self, text, started, evidence):
        reasoning, call = text, None
        action_started_at = None
        try:
            reasoning, parsed = parse_output(text, self.tools)
            call = validate_call(parsed, self.tools)
        except (ValueError, KeyError, TypeError):
            status = {"feedback": "Invalid tool call.", "effective": False}
        else:
            try:
                dispatched_at = time.perf_counter()
                if call["name"] in ("memory_search", "inspect_memory_image"):
                    status = self._memory(call)
                else:
                    status = self.environment.step(call, self.observation)
                action_started_at = status.get("action_started_at", dispatched_at)
            except ValueError as exc:
                status = {"feedback": str(exc), "effective": False}
        completed_at = status.get("action_completed_at")
        elapsed = None
        if action_started_at is not None:
            elapsed = (time.perf_counter() if completed_at is None else completed_at) - started
        capture_cache = {}
        captured_frames = [(seconds, self._snapshot_frame(frame, capture_cache))
                           for seconds, frame in status.get("captures", [])]
        observation, scripted = self._after_scripted(self.environment.observe())
        if status.get("memory_image") is not None:
            observation = observation | {"memory_image": status["memory_image"]}
        self._set_observation(observation, None if scripted else capture_cache)
        verdict = None
        if self.judge:
            verdict = score_decision(evidence, {"reasoning": reasoning, "tool_call": call},
                                     judge=self.judge, require_evidence=self.require_judge_evidence)
        effective = status.get("effective")
        if effective is None and verdict:
            effective = verdict["effective"]
        step = len(self.memory) + 1
        step_id = str(step)
        event = {"stage": evidence["stage"], "state": evidence["state"], "reasoning": reasoning,
                 "action": call, "feedback": status["feedback"],
                 "next_state": self.observation.get("state", "")}
        memory_frame = self.current_view.get("frame")
        frame_files = {}

        def save_frame(frame, label):
            if frame is None or not hasattr(frame, "save"):
                return str(frame) if frame is not None else None
            if self.artifact_dir is None:
                return None
            identity = id(frame)
            cached = frame_files.get(identity) or self.frame_files.get(identity)
            if cached and cached[0] is frame:
                file = cached[1]
            else:
                file = self.artifact_dir / f"{step:05d}_{label}.png"
                frame.save(file)
            frame_files[identity] = (frame, file)
            return str(file)

        logged_evidence = evidence.copy()
        for key in ("frame", "memory_image"):
            logged_evidence[key] = save_frame(evidence[key], key)
        logged_evidence["frames"] = [save_frame(image, f"pre_{index:02d}")
                                     for index, image in enumerate(evidence.get("frames", []), 1)]
        record = {"step": step, "step_id": step_id, "evidence": logged_evidence, "reasoning": reasoning,
                  "raw_output": text, "action": call, "feedback": status["feedback"], "judge": verdict,
                  "effective": effective, "latency_seconds": elapsed,
                  "action_started_at": action_started_at,
                  "action_source_timestamp": status.get("action_source_timestamp")}
        if "captures" in status:
            captures = []
            for index, (seconds, image) in enumerate(captured_frames, 1):
                entry = {"seconds_after_action": seconds}
                frame_path = save_frame(image, f"post_{index:02d}")
                if frame_path is not None:
                    entry["frame"] = frame_path
                captures.append(entry)
            record.update(post_action_frames=captures, capture_stop=status["capture_stop"],
                          coordinates=status["coordinates"])
        if self.artifact_dir and hasattr(memory_frame, "save"):
            memory_frame = Path(save_frame(memory_frame, "observed")).resolve()
        self.frame_files = frame_files
        self.memory.append(event, memory_frame)
        return record

    def done(self):
        return self.environment.done() or len(self.memory) >= int(self.checkpoint["budget"])


def run_checkpoint(agent, environment, checkpoint, *, judge=None, artifact_dir=None,
                   memory_config=None, low_quality_steps=48, quality_threshold=0.32, on_step=None,
                   require_judge_evidence=False):
    if type(low_quality_steps) is not int or low_quality_steps < 1:
        raise ValueError("low_quality_steps must be a positive integer")
    if type(quality_threshold) not in (int, float) or not 0 <= quality_threshold <= 1:
        raise ValueError("quality_threshold must be in [0, 1]")
    episode = Episode(environment, checkpoint, judge, artifact_dir, memory_config,
                      require_judge_evidence=require_judge_evidence)
    actions = []
    achievements = {}
    current_achievements = getattr(environment, "achievements", None)

    def record_achievements():
        if current_achievements is not None:
            for name, completed in outcome_map(current_achievements(), allow_empty=True).items():
                achievements[name] = achievements.get(name, False) or completed

    record_achievements()
    previous_execution = None
    emitted = 0
    low_quality_run = 0
    stop_reason = None
    checkpoint_started_at = time.perf_counter()
    while not episode.done():
        context, evidence = episode.build_context()
        started = time.perf_counter()
        prefix = agent.prefix(context, episode.tools, episode.resolve)
        ids = next(agent.generate(prefix))
        record = episode.apply(agent.decode(ids), started, evidence)
        record_achievements()
        executed_at = record.pop("action_started_at")
        source_timestamp = record.pop("action_source_timestamp")
        record["execution_offset_seconds"] = None if executed_at is None else executed_at - checkpoint_started_at
        record["step_interval_seconds"] = None
        verdict = record["judge"] or {}
        quality = verdict.get("quality")
        if judge is not None and quality is None:
            raise ValueError("Evaluation judge must provide quality when any criterion is unrated")
        low_quality_run = low_quality_run + 1 if quality is not None and quality < quality_threshold else 0
        record["scores"] = verdict.get("scores", dict.fromkeys(CRITERIA))
        record["quality"] = quality
        record["consecutive_low_quality_steps"] = low_quality_run
        if executed_at is not None:
            if previous_execution is not None:
                previous_index, previous_started, previous_source = previous_execution
                if previous_source is not None and source_timestamp is not None:
                    interval = source_timestamp - previous_source
                else:
                    interval = executed_at - previous_started
                actions[previous_index]["step_interval_seconds"] = interval
            if on_step:
                for completed in actions[emitted:]:
                    on_step(completed)
                emitted = len(actions)
            previous_execution = len(actions), executed_at, source_timestamp
        actions.append(record)
        if low_quality_run >= low_quality_steps:
            stop_reason = "low_quality"
            break
    if stop_reason is None:
        stop_reason = "environment_terminal" if environment.done() else "budget"
    if actions:
        actions[-1]["stop_reason"] = stop_reason
    if on_step:
        for completed in actions[emitted:]:
            on_step(completed)
    objectives = environment.objectives()
    trace = {"game": checkpoint["game"], "checkpoint": checkpoint["id"],
             "objectives": list(objectives.values()), "objective_status": objectives,
             "stopped_at_step": len(actions), "stop_reason": stop_reason,
             "actions": actions}
    if achievements:
        trace["achievements"] = achievements
    return trace
