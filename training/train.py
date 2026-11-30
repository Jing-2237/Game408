"""Train GameHunter with verl FSDP. Launch with torchrun."""
import argparse
import json
import math
import os
import random
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

from evaluation.adapters import load_callable, managed_environment, outcome_map
from evaluation.judge import build_judge
from evaluation.rollout import Episode
from evaluation.run import load_checkpoints, read_config, write_json
from models.gamehunter import (
    fit_live_prefix, load_agent, parse_output, resolve_inference_assets, snapshot_live_context, strip_json_fence,
)
from training.dataset import action, load_training_split
from training.objectives import distill_job, grpo_jobs, opd_batch_metrics, prepare_group, should_intervene, supervised_job


class Trainer:
    def __init__(self, cfg, agent):
        self.cfg, self.agent = cfg, agent
        self.output = Path(cfg["output_dir"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = cfg.get("seed", 42)
        self.random = random.Random(self.seed)
        self.updates = 0

    def reached_limit(self):
        maximum = self.cfg.get("max_updates")
        return maximum is not None and self.updates >= maximum

    def update(self, jobs):
        if not jobs:
            return
        metrics = self.agent.update(jobs)
        self.updates += 1
        log = {"stage": self.cfg["stage"], "update": self.updates, **metrics}
        if self.cfg["stage"] == "opd":
            log.update(opd_batch_metrics(jobs))
        print(json.dumps(log), flush=True)
        with (self.output / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(log) + "\n")
        every = self.cfg.get("save_every", 0)
        if every and self.updates % every == 0:
            self.agent.save(self.output / f"step-{self.updates:06d}", self.updates)

    def record_opd_windows(self, reports, updated):
        with (self.output / "opd_windows.jsonl").open("a", encoding="utf-8") as stream:
            for report in reports:
                entry = {"update": self.updates if updated else None, **report}
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def save(self):
        if not self.updates:
            raise ValueError(f"{self.cfg['stage']} did not produce any optimizer updates")
        self.agent.save(self.output / "final", self.updates,
                        distributed=self.cfg.get("save_verl_checkpoint", True))
        write_json(self.output / "training_summary.json", {
            "stage": self.cfg["stage"], "updates": self.updates, "seed": self.seed,
            "framework": "verl", "strategy": "fsdp", "world_size": self.agent.world_size,
            "student_input": self.cfg.get("model"), "student_input_adapter": self.cfg.get("adapter"),
            "optimizer_initialized": "new",
        })


class TeacherRouter:
    def __init__(self, cfg):
        self.default = cfg.get("teacher")
        self.mapping = cfg.get("teachers", {})
        if isinstance(self.mapping, str):
            self.mapping = read_config(self.mapping)
        if not isinstance(self.mapping, dict):
            raise ValueError("teachers must map game IDs to stage mappings")
        self.device = cfg.get("teacher_device")
        self.student_cfg = cfg
        self.adapter_capacity = cfg.get("teacher_adapter_cache_size", 6)
        default_backbones = cfg.get("parallel_games", 1) if cfg.get("stage") == "opd" else 1
        self.backbone_capacity = cfg.get("teacher_backbone_cache_size", default_backbones)
        self.assets = {}
        self.backbones = OrderedDict()
        self.active_backbone = None
        self.active_teacher = None
        self.active_route = None
        self.adapter_count = 0

    def configuration(self, game, stage):
        game_map = self.mapping.get(game, {})
        if not isinstance(game_map, dict):
            raise ValueError(f"Teacher mapping for {game} must be keyed by stage")
        entry = game_map.get(str(stage)) or game_map.get("*") or self.default
        if not entry:
            raise ValueError(f"No teacher configured for {game!r}, stage {stage!r}")
        if not isinstance(entry, (str, dict)):
            raise ValueError(f"Teacher for {game!r}, stage {stage!r} must be a path or a model configuration")
        cfg = {"model": entry} if isinstance(entry, str) else entry.copy()
        if not isinstance(cfg.get("model"), str) or not cfg["model"]:
            raise ValueError(f"Teacher for {game!r}, stage {stage!r} requires model")
        if self.device:
            cfg.setdefault("device", self.device)
        cfg.setdefault("max_context", self.student_cfg.get("max_context", 16384))
        cfg.setdefault("max_new_tokens", self.student_cfg.get("max_new_tokens", 512))
        return cfg

    def select(self, game, stage):
        cfg = self.configuration(game, stage)
        teacher_key = json.dumps(cfg, sort_keys=True)
        if teacher_key not in self.assets:
            self.assets[teacher_key] = resolve_inference_assets(cfg)
        assets = self.assets[teacher_key]
        if assets.shareable:
            backbone_key = (assets.base, assets.revision, cfg.get("device"), cfg.get("dtype"))
        else:
            backbone_key = (teacher_key,)

        if backbone_key != self.active_backbone:
            if self.active_backbone is not None:
                if self.backbone_capacity == 1:
                    self.backbones.pop(self.active_backbone)
                else:
                    parked, _ = next(iter(self.backbones[self.active_backbone].values()))
                    parked.model.to("cpu")
                    del parked
            self.active_backbone = self.active_teacher = self.active_route = None
            if backbone_key in self.backbones:
                recalled, _ = next(iter(self.backbones[backbone_key].values()))
                recalled.model.to(recalled.device)
                self.backbones.move_to_end(backbone_key)
            elif len(self.backbones) >= self.backbone_capacity:
                self.backbones.popitem(last=False)

        group = self.backbones.get(backbone_key)
        if group is None:
            group = OrderedDict()
        if teacher_key not in group:
            shared, _ = next(iter(group.values()), (None, None))
            name = "default"
            if assets.shareable:
                self.adapter_count += 1
                name = f"teacher_{self.adapter_count}"
            teacher = load_agent(cfg, assets=assets, shared_model=shared.model if shared else None,
                                 adapter_name=name)
            group[teacher_key] = (teacher, name)
            self.backbones[backbone_key] = group
        teacher, name = group[teacher_key]
        if self.active_teacher != teacher_key:
            if assets.shareable:
                teacher.model.set_adapter(name)
            teacher.model.requires_grad_(False)
            teacher.model.eval()
        group.move_to_end(teacher_key)
        if len(group) > self.adapter_capacity:
            _, (_, expired) = group.popitem(last=False)
            teacher.model.delete_adapter(expired)
        self.active_backbone, self.active_teacher = backbone_key, teacher_key
        self.active_route = (game, str(stage))
        return teacher


def batches(values, batch_size):
    for offset in range(0, len(values), batch_size):
        yield values[offset:offset + batch_size]


def game_batches(checkpoints, parallel_games):
    pending = defaultdict(deque)
    for checkpoint in checkpoints:
        pending[checkpoint["game"]].append(checkpoint)
    while pending:
        group = []
        for game in list(pending)[:parallel_games]:
            queue = pending.pop(game)
            group.append(queue.popleft())
            if queue:
                pending[game] = queue
        yield group


def curriculum(cfg):
    rounds = defaultdict(list)
    groups = defaultdict(set)
    assignments = {}
    held_out = held_out_games(cfg)
    for row in load_checkpoints(cfg):
        round_id, group = int(row["round"]), int(row["group"])
        if round_id < 1 or not 1 <= group <= 7:
            raise ValueError("Curriculum requires a positive round and a training group in [1, 7]")
        game = row["game"]
        if game in held_out:
            raise ValueError(f"Held-out game in online curriculum: {game!r}")
        if assignments.setdefault(game, group) != group:
            raise ValueError(f"{game!r} appears in more than one curriculum group")
        groups[group].add(game)
        if len(groups[group]) > 6:
            raise ValueError(f"Curriculum group {group} contains more than six games")
        rounds[(round_id, group)].append(row)
    return [rounds[key] for key in sorted(rounds)]


def held_out_games(cfg):
    values = cfg.get("held_out_games")
    if values is None:
        return set()
    if isinstance(values, str):
        values = read_config(values)
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("held_out_games must be a list of game IDs or a JSON file containing that list")
    return set(values)


def check_online_inputs(cfg):
    if cfg["stage"] == "sft":
        return {}
    environment = cfg["environment"]
    kind = environment["type"]
    if kind in ("desktop", "desktop_bridge"):
        if not environment.get("objective_checker"):
            raise ValueError("Desktop training requires environment.objective_checker")
        if kind == "desktop" and cfg.get("parallel_games", 1) > 1:
            raise ValueError("One local desktop supports one active game")
    elif kind != "graph":
        load_callable(kind)
    callbacks = [environment.get(key) for key in ("grounder", "objective_checker", "scripted_segment")]
    callbacks.append((cfg.get("memory") or {}).get("summarizer"))
    if cfg["stage"] == "grpo":
        callbacks.extend((cfg["verify_teacher_action"], cfg["action_evaluator"]))
    else:
        callbacks.extend((cfg["judge"], cfg.get("teacher_context")))
        if cfg["opd_grouping"] not in ("topk_sampled_tail", "verl_topk_tail"):
            callbacks.append(cfg["opd_grouping"])
    for spec in callbacks:
        if spec:
            load_callable(spec)

    router = TeacherRouter(cfg)
    rounds = curriculum(cfg)
    checkpoints = [item for group in rounds for item in group]
    if kind in ("desktop", "desktop_bridge"):
        profiles = {item["game"]: environment | environment.get("games", {}).get(item["game"], {})
                    for item in checkpoints}
        seen_games = set()
        for item in checkpoints:
            game = item["game"]
            profile = profiles[game]
            if not (profile.get("window_title") or item.get("window_title")):
                raise ValueError(f"Set the desktop window title for {game!r}")
            if game in seen_games and not profile.get("restore_command"):
                raise ValueError(f"Set restore_command for consecutive checkpoints of {game!r}")
            seen_games.add(game)
            if kind == "desktop_bridge":
                port = profile.get("desktop_port")
                if type(port) is not int or not 1 <= port <= 65535:
                    raise ValueError(f"Set desktop_port for {game!r}")
        if kind == "desktop_bridge" and cfg["stage"] == "opd":
            for group in rounds:
                for batch in game_batches(group, cfg.get("parallel_games", 1)):
                    ports = {profiles[item["game"]]["desktop_port"] for item in batch}
                    if len(ports) != len(batch):
                        raise ValueError("Concurrent OPD games need distinct desktop controller ports")
    stages = set()
    devices = set()
    for item in checkpoints:
        start_stage = item.get("stage", "")
        if kind == "graph":
            known = {state["stage"] if state.get("stage") not in ("", None) else start_stage
                     for state in item["states"].values()}
        else:
            known = {start_stage}
        for stage in known:
            key = (item["game"], stage)
            if key in stages:
                continue
            teacher = router.configuration(*key)
            devices.add(teacher.get("device", "cuda:0"))
            for field in ("model", "adapter", "processor"):
                value = teacher.get(field)
                if value:
                    path = Path(value).expanduser()
                    if (path.is_absolute() or value.startswith(".")) and not path.is_dir():
                        raise FileNotFoundError(f"Teacher {key}: {field} directory {path}")
            stages.add(key)
    return {"checkpoints": len(checkpoints), "teacher_stage_routes": len(stages), "teacher_devices": sorted(devices)}


def require_completed_stage(episode, cfg):
    if not cfg.get("require_stage_completion", True):
        return
    incomplete = [goal for goal, done in outcome_map(episode.environment.objectives()).items() if not done]
    if incomplete:
        checkpoint = episode.checkpoint
        raise RuntimeError(f"{checkpoint['game']}/{checkpoint['id']}: incomplete stage objectives: "
                           + ", ".join(incomplete))


def train_sft(trainer):
    cfg, student = trainer.cfg, trainer.agent
    source, examples = load_training_split(
        cfg["data"], cfg.get("split", "train"), revision=cfg.get("revision"),
        subdir=cfg.get("subdir"), limit=cfg.get("limit"), game=cfg.get("game"),
    )
    if cfg.get("expected_game_count") and not cfg.get("limit"):
        games = {example.game for example in examples if example.game}
        if len(games) != cfg["expected_game_count"]:
            raise ValueError(f"Expected {cfg['expected_game_count']} training games, found {len(games)}")
    overlap = {example.game for example in examples}.intersection(held_out_games(cfg))
    if overlap:
        raise ValueError(f"Held-out games in student SFT: {sorted(overlap)}")
    if cfg.get("omit_reasoning"):
        examples = [item for item in examples if item.target.get("tool_calls") and item.weights[1] > 0]
        if not examples:
            raise ValueError("Action-only SFT requires supervised tool calls")
    epochs = cfg.get("epochs") or 4
    for _ in range(epochs):
        trainer.random.shuffle(examples)
        for batch in batches(examples, cfg.get("batch_size", student.world_size)):
            trainer.update([
                supervised_job(student, item, source.file, 1 / len(batch),
                               omit_reasoning=cfg.get("omit_reasoning", False))
                for item in batch
            ])
            if trainer.reached_limit():
                return


def fixed_reasoning(text):
    def mask_actions(value):
        if isinstance(value, dict):
            return {key: mask_actions(item) for key, item in value.items()
                    if key not in ("decision", "action", "tool_call", "tool_calls")}
        if isinstance(value, list):
            return [mask_actions(item) for item in value]
        return value

    text = strip_json_fence(text)
    try:
        structured = json.loads(text)
    except ValueError:
        return text
    masked = mask_actions(structured)
    return json.dumps(masked, ensure_ascii=False) if masked else ""


def update_grpo(trainer, groups):
    for _ in range(trainer.cfg.get("policy_epochs", 1)):
        trainer.update([job for group in groups for job in grpo_jobs(group, trainer.cfg, 1 / len(groups))])
        if trainer.reached_limit():
            return


def train_grpo(trainer):
    cfg, student = trainer.cfg, trainer.agent
    evaluator = load_callable(cfg["action_evaluator"])
    verifier = load_callable(cfg["verify_teacher_action"])
    router = TeacherRouter(cfg)
    with managed_environment(cfg["environment"]) as environment:
        batch_size = cfg.get("batch_size", 1)
        for checkpoints in curriculum(cfg):
            groups = []
            for checkpoint in checkpoints:
                episode = Episode(environment, checkpoint, memory_config=cfg.get("memory"))
                while not episode.done():
                    context, evidence = episode.build_context()
                    teacher = router.select(checkpoint["game"], evidence["stage"])
                    prefix, context = fit_live_prefix(teacher, context, episode.tools, episode.resolve,
                                                      teacher.max_new_tokens)
                    output = teacher.decode(next(teacher.generate(prefix)))
                    del teacher
                    reasoning, proposed = parse_output(output, episode.tools)
                    reference = action(verifier(evidence, reasoning, proposed, checkpoint))
                    group = prepare_group(student, context, episode.tools, fixed_reasoning(reasoning),
                                          reference, episode.resolve, cfg, evaluator, evidence=evidence)
                    applied = json.dumps({"reasoning": reasoning, "action": reference}, ensure_ascii=False)
                    outcome = episode.apply(applied, time.perf_counter(), evidence)
                    if outcome["action_started_at"] is None:
                        raise RuntimeError(f"Verified teacher action did not execute: {outcome['feedback']}")
                    groups.append(group)
                    if len(groups) == batch_size:
                        update_grpo(trainer, groups)
                        groups.clear()
                        if trainer.reached_limit():
                            return
                require_completed_stage(episode, cfg)
            if groups:
                update_grpo(trainer, groups)
                if trainer.reached_limit():
                    return


def rollout_window(agent, episode, cfg, teacher_input):
    size = cfg.get("window_size", 16)
    threshold = cfg.get("threshold", 0.32)
    schedule = cfg.get("window_schedule", "sliding")
    scores, steps = [], []
    start = len(episode.memory)
    reason = None
    while not episode.done():
        context, evidence = episode.build_context()
        started = time.perf_counter()
        stage = evidence["stage"]
        student_prefix, context = fit_live_prefix(agent, context, episode.tools, episode.resolve,
                                                  cfg.get("max_new_tokens", 512))
        ids = next(agent.generate(student_prefix, temperature=cfg.get("temperature", 1.0)))
        output = agent.decode(ids)
        teacher_context = context
        if teacher_input:
            context_copy, evidence_copy = deepcopy((context, evidence))
            extra = teacher_input(context_copy, evidence_copy, episode.checkpoint)
            if isinstance(extra, str):
                if extra:
                    teacher_context = [*context, {"role": "user", "content": extra}]
            elif isinstance(extra, list) and extra[:len(context)] == context:
                teacher_context = [*context, *extra[len(context):]]
            else:
                raise ValueError("teacher_context must return supplemental text or append messages to the shared input")
        teacher_context = snapshot_live_context(teacher_context, episode.resolve)
        step = episode.apply(output, started, evidence)
        verdict = step["judge"]
        score, reliable = verdict["quality"], verdict["teacher_reliable"]
        if score is None and schedule == "sliding":
            raise ValueError("Sliding OPD requires judge quality for steps with unrated criteria")
        if reliable is None:
            raise ValueError("OPD requires a teacher_reliable verdict for each decision")
        scores.append(score)
        steps.append((student_prefix, teacher_context, stage, ids) if reliable else None)
        if len(scores) > size:
            scores.pop(0)
            steps.pop(0)
        if schedule == "sliding" and should_intervene(scores, size, threshold):
            reason = "quality_trigger"
            break
        if schedule == "stepwise" or (schedule == "full" and len(steps) == size):
            reason = schedule
            break
    if episode.done():
        reason = "environment_terminal" if episode.environment.done() else "budget"
    end = len(episode.memory)
    decisions = [step for step in steps if step is not None]
    return decisions, {
        "game": episode.checkpoint["game"], "checkpoint": episode.checkpoint["id"],
        "rollout_start_step": start + 1 if end > start else None, "end_step": end,
        "free_exploration_steps": end - start,
        "window_start_step": end - len(steps) + 1 if steps else None,
        "window_steps": len(steps), "reliable_steps": len(decisions),
        "window_product": math.prod(scores) if scores and None not in scores else None,
        "schedule": schedule, "threshold": threshold, "stop_reason": reason,
    }


def opd_jobs(trainer, router, windows, grouping):
    valid = [collection for collection in windows if collection]
    pending = OrderedDict()
    jobs = []
    for collection in valid:
        weight = 1 / (len(valid) * len(collection))
        for episode, step in collection:
            _, _, stage, _ = step
            route = episode.checkpoint["game"], str(stage)
            pending.setdefault(route, []).append((len(jobs), episode, step, weight))
            jobs.append(None)
    if router.active_route in pending:
        pending.move_to_end(router.active_route, last=False)
    for route, decisions in pending.items():
        teacher = router.select(*route)
        for index, episode, (student_prefix, teacher_context, _, ids), weight in decisions:
            jobs[index] = distill_job(trainer.agent, teacher, student_prefix, teacher_context,
                                      episode.tools, ids, episode.resolve, trainer.cfg, grouping, weight)
        del teacher
    return jobs


def train_opd(trainer):
    cfg = trainer.cfg
    judge = build_judge(cfg["judge"])
    teacher_input = load_callable(cfg["teacher_context"]) if cfg.get("teacher_context") else None
    grouping = (None if cfg["opd_grouping"] in ("topk_sampled_tail", "verl_topk_tail")
                else load_callable(cfg["opd_grouping"]))
    router = TeacherRouter(cfg)
    parallel_games = cfg.get("parallel_games", 1)
    environment_cfg = cfg["environment"]
    kind = environment_cfg.get("type", "desktop")
    if kind == "desktop" and parallel_games != 1:
        raise ValueError("Desktop OPD needs one focused game per environment")
    seen_games = set()
    for checkpoints in curriculum(cfg):
        for group in game_batches(checkpoints, parallel_games):
            if kind in ("desktop", "desktop_bridge"):
                ports = set()
                for checkpoint in group:
                    game = checkpoint["game"]
                    profile = environment_cfg | environment_cfg.get("games", {}).get(game, {})
                    if game in seen_games and not profile.get("restore_command"):
                        raise ValueError("Set restore_command for consecutive checkpoints on one desktop")
                    seen_games.add(game)
                    port = profile.get("desktop_port")
                    if kind == "desktop_bridge" and port in ports:
                        raise ValueError("Concurrent desktop environments need distinct controller ports")
                    ports.add(port)
            with ExitStack() as stack:
                episodes = []
                for checkpoint in group:
                    environment = stack.enter_context(managed_environment(cfg["environment"]))
                    episodes.append(Episode(environment, checkpoint, judge, memory_config=cfg.get("memory"),
                                            require_judge_evidence=True))
                cohort = episodes
                while episodes:
                    windows = defaultdict(list)
                    reports = []
                    for episode in episodes:
                        decisions, report = rollout_window(trainer.agent, episode, cfg, teacher_input)
                        windows[episode.checkpoint["game"]].extend((episode, step) for step in decisions)
                        reports.append(report)
                    jobs = opd_jobs(trainer, router, windows.values(), grouping)
                    trainer.update(jobs)
                    trainer.record_opd_windows(reports, updated=bool(jobs))
                    if trainer.reached_limit():
                        return
                    episodes = [episode for episode in episodes if not episode.done()]
                for episode in cohort:
                    require_completed_stage(episode, cfg)


def validate(cfg):
    stage = cfg["stage"]
    if stage not in ("sft", "grpo", "opd"):
        raise ValueError("stage must be sft, grpo or opd")
    required = ["model", "output_dir"]
    if stage == "sft":
        required.append("data")
    else:
        required.extend(("checkpoint_manifest", "environment"))
        if not cfg.get("environment", {}).get("type"):
            raise ValueError("Online training requires environment.type")
        if not (cfg.get("teacher") or cfg.get("teachers")):
            raise ValueError("Online training requires a stage teacher mapping")
    if stage == "grpo":
        required.extend(("action_evaluator", "verify_teacher_action", "teacher_ce_weight", "clip",
                         "temperature", "advantage_epsilon"))
    if stage == "opd":
        required.extend(("judge", "opd_grouping"))
        group_spec = cfg.get("opd_grouping")
        if group_spec in ("topk_sampled_tail", "verl_topk_tail"):
            required.append("opd_top_k")
        elif group_spec and (not isinstance(group_spec, str) or ":" not in group_spec):
            raise ValueError("opd_grouping must be topk_sampled_tail, verl_topk_tail or module:function")
    missing = [name for name in required if not cfg.get(name)]
    if missing:
        raise ValueError("Required configuration for " + stage + ": " + ", ".join(missing))
    for name in ("limit", "max_updates", "epochs", "policy_epochs", "batch_size", "parallel_games",
                 "window_size", "opd_top_k", "max_context", "max_new_tokens", "lora_rank", "lora_alpha", "gpus",
                 "teacher_adapter_cache_size", "teacher_backbone_cache_size"):
        number = cfg.get(name)
        if number is not None and (type(number) is not int or number < 1):
            raise ValueError(f"{name} must be a positive integer")
    for name in ("clip", "teacher_ce_weight", "temperature", "advantage_epsilon"):
        number = cfg.get(name)
        if number is not None and (
            type(number) not in (float, int) or not math.isfinite(number) or not number > 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if cfg.get("clip", 0.2) >= 1:
        raise ValueError("GRPO clip must be smaller than one")
    if type(cfg.get("require_stage_completion", True)) is not bool:
        raise ValueError("require_stage_completion must be boolean")
    if not 0 <= cfg.get("threshold", 0.32) <= 1:
        raise ValueError("OPD threshold must be in [0, 1]")
    if cfg.get("window_schedule", "sliding") not in ("sliding", "full", "stepwise"):
        raise ValueError("window_schedule must be sliding, full, or stepwise")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=("sft", "grpo", "opd"))
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--base-model")
    parser.add_argument("--data")
    parser.add_argument("--split")
    parser.add_argument("--game")
    parser.add_argument("--teachers", help="Stage teacher mapping JSON for GRPO or OPD")
    parser.add_argument("--teacher-device", help="Device for frozen teacher inference on rank zero")
    parser.add_argument("--teacher-backbone-cache-size", type=int, help="Active and CPU-cached teacher backbones")
    parser.add_argument("--output-dir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--gpus", type=int)
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--validate-config", action="store_true")
    validation.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args(argv)
    cfg = read_config(args.config) if args.config else {}
    for key, value in vars(args).items():
        if key not in ("config", "validate_config", "check_inputs") and value is not None:
            cfg[key] = value
    cfg.setdefault("stage", "sft")
    cfg.setdefault("gpus", 8)
    try:
        validate(cfg)
    except ValueError as error:
        parser.error(str(error))
    if args.validate_config:
        print(json.dumps({"stage": cfg["stage"], "gpus": cfg["gpus"], "framework": "verl", "strategy": "fsdp"}))
        return
    if args.check_inputs:
        from transformers import AutoProcessor
        from training.verl_backend import resolve_model

        try:
            online = check_online_inputs(cfg)
            model, adapter, processor, _, revision = resolve_model(cfg)
            AutoProcessor.from_pretrained(processor, local_files_only=True)
        except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps({"stage": cfg["stage"], "student_fsdp_ranks": cfg["gpus"],
                          "model": model, "adapter": adapter, "processor": processor,
                          "base_revision": revision, **online}, ensure_ascii=False))
        return
    if int(os.environ.get("WORLD_SIZE", 0)) != cfg["gpus"]:
        parser.error(f"Launch with torchrun --nproc-per-node={cfg['gpus']} or set --gpus to WORLD_SIZE")

    import torch

    local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", cfg["gpus"]))
    if torch.cuda.device_count() < local_ranks:
        parser.error(f"{local_ranks} local training ranks need at least that many visible CUDA devices "
                     f"(found {torch.cuda.device_count()})")

    from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
    from training.verl_backend import DistributedStudent

    _, rank, world_size = initialize_global_process_group()
    torch.manual_seed(cfg.get("seed", 42))
    try:
        student = DistributedStudent(cfg, rank, world_size)
        if rank != 0:
            student.listen()
            return
        trainer = Trainer(cfg, student)
        try:
            {"sft": train_sft, "grpo": train_grpo, "opd": train_opd}[cfg["stage"]](trainer)
            trainer.save()
        finally:
            student.stop()
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    main()
