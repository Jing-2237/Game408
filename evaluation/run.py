"""Score saved traces or evaluate a model on static records or live game checkpoints."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath

from evaluation.adapters import load_callable, managed_environment
from evaluation.judge import action_match, build_judge, required_parameters
from evaluation.metrics import summarize_runs
from evaluation.rollout import run_checkpoint, tool_list, validate_call
from models.gamehunter import load_agent, parse_output
from training.dataset import DatasetSource, load_training_split, read_jsonl, safe_relative


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_checkpoints(cfg):
    source = cfg.get("checkpoint_data")
    if source:
        revision = cfg.get("checkpoint_revision")
        manifest_source = DatasetSource(source, revision, cfg.get("checkpoint_subdir", ""))
        if manifest_source.local and not manifest_source.root.is_dir():
            raise ValueError("checkpoint_data must be a directory or a Hugging Face dataset")
        manifest = safe_relative(cfg["checkpoint_manifest"])
        path = manifest_source.file(manifest)
        asset_subdir = cfg.get("checkpoint_asset_subdir")
        if asset_subdir is None:
            base = PurePosixPath(manifest_source.prefix, manifest).parent
            asset_subdir = base.as_posix() if base.parts else ""
        root = DatasetSource(source, manifest_source.revision, asset_subdir)
    else:
        path = Path(cfg["checkpoint_manifest"]).expanduser().resolve()
        root = path.parent
    rows = list(read_jsonl(path)) if path.suffix == ".jsonl" else read_config(path)
    if isinstance(rows, dict):
        rows = rows["checkpoints"]
    defaults = cfg.get("checkpoint_defaults", {})
    checkpoint_tools = cfg.get("tools")
    if isinstance(checkpoint_tools, str):
        checkpoint_tools = read_config(checkpoint_tools)
    result = []
    seen = set()
    for row in rows:
        entry = defaults | row | {"_root": root}
        entry["id"], entry["game"] = str(entry["id"]), str(entry["game"])
        identity = (entry["game"], entry["id"])
        if identity in seen:
            raise ValueError(f"Duplicate checkpoint {identity!r}")
        seen.add(identity)
        entry["tools"] = tool_list(entry.get("tools") or checkpoint_tools)
        if type(entry["budget"]) is not int or entry["budget"] <= 0:
            raise ValueError(f"{identity!r}: budget must be positive")
        result.append(entry)
    if not result:
        raise ValueError("Checkpoint manifest is empty")
    if cfg.get("expected_checkpoints") and len(result) != cfg["expected_checkpoints"]:
        raise ValueError(f"Expected {cfg['expected_checkpoints']} checkpoints, found {len(result)}")
    games = len({record["game"] for record in result})
    if cfg.get("expected_games") and games != cfg["expected_games"]:
        raise ValueError(f"Expected {cfg['expected_games']} checkpoint games, found {games}")
    return result


def evaluate_offline(agent, cfg):
    source, examples = load_training_split(
        cfg["data"], cfg.get("split", "test"), revision=cfg.get("revision"),
        subdir=cfg.get("subdir"), limit=cfg.get("limit")
    )
    evaluator = load_callable(cfg["action_evaluator"]) if cfg.get("action_evaluator") else None
    buckets = {"overall": Counter()}
    predictions = []
    for item in examples:
        reference = item.reference
        if reference is None:
            continue
        prefix = agent.prefix(item.context, item.tools, source.file)
        output = agent.decode(next(agent.generate(prefix)))
        try:
            reasoning, candidate = parse_output(output, item.tools)
            validate_call(candidate, item.tools)
        except (KeyError, TypeError, ValueError):
            reasoning, candidate = output, None
        comparison = {"messages": item.context, "tools": item.tools, "resolve": source.file}
        _, correct = action_match(candidate, reference, comparison, evaluator,
                                  required=required_parameters(item.tools, reference))
        flags = {
            "total": 1, "valid": candidate is not None, "tool_name": bool(candidate and candidate["name"] == reference["name"]),
            "exact_action": candidate == reference, "correct_action": correct,
        }
        for key in ("overall", f"game/{item.game or 'unknown'}", f"horizon/{item.horizon or 'unknown'}"):
            buckets.setdefault(key, Counter()).update(flags)
        predictions.append({"id": item.sample_id, "game": item.game, "horizon": item.horizon,
                            "reference": reference, "prediction": candidate, "correct": correct,
                            "reasoning": reasoning, "raw_output": output})
    if not predictions:
        raise ValueError("No records with a reference action")
    report = {}
    for key, counts in buckets.items():
        count = counts["total"]
        report[key] = {"n": count} | {
            name + "_percent": 100 * counts[name] / count for name in
            ("valid", "tool_name", "exact_action", "correct_action")
        }
    return report, predictions


def checkpoint_shard(checkpoints, rank, world_size):
    # Assign each game and its saves to one worker.
    owners = {}
    for index, checkpoint in enumerate(checkpoints):
        owner = owners.setdefault(checkpoint["game"], len(owners) % world_size)
        if owner == rank:
            yield index, checkpoint


def step_summary(game, checkpoint, record):
    return {"game": game, "checkpoint": checkpoint, **{key: record[key] for key in (
        "step", "scores", "quality", "step_interval_seconds", "latency_seconds",
        "consecutive_low_quality_steps",
    )}, "stop_reason": record.get("stop_reason")}


def evaluate_live(agent, cfg, output, rank=0, world_size=1):
    checkpoints = load_checkpoints(cfg)
    game, checkpoint_id = cfg.get("game"), cfg.get("checkpoint")
    checkpoints = [item for item in checkpoints if (game is None or item["game"] == game)
                   and (checkpoint_id is None or item["id"] == checkpoint_id)]
    if not checkpoints:
        raise ValueError("No checkpoints match the game and checkpoint selection")
    if checkpoint_id is not None and len(checkpoints) != 1:
        raise ValueError("Use --game to identify the checkpoint")
    limit = cfg.get("limit")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        checkpoints = checkpoints[:limit]
    env_cfg = cfg["environment"] | {"worker_rank": rank, "worker_count": world_size}
    if world_size > 1 and env_cfg.get("type") == "desktop_bridge":
        assign = {}
        for owner in range(world_size):
            for _, checkpoint in checkpoint_shard(checkpoints, owner, world_size):
                profile = env_cfg.get("games", {}).get(checkpoint["game"], {})
                port = profile.get("desktop_port", env_cfg.get("desktop_port"))
                if type(port) is not int or not 1 <= port <= 65535:
                    raise ValueError(f"Set desktop_port for {checkpoint['game']}")
                if assign.setdefault(port, owner) != owner:
                    raise ValueError(f"Desktop port {port} is shared by multiple evaluation workers")
    judge = build_judge(cfg.get("judge"))
    traces = []
    shard = list(checkpoint_shard(checkpoints, rank, world_size))
    if shard:
        target = output / (f"traces.rank{rank:02d}.json" if world_size > 1 else "traces.json")
        step_path = output / (f"steps.rank{rank:02d}.jsonl" if world_size > 1 else "steps.jsonl")
        output.mkdir(parents=True, exist_ok=True)
        with managed_environment(env_cfg) as environment, step_path.open("w", encoding="utf-8") as stream:
            for index, checkpoint in shard:
                def on_step(record):
                    row = step_summary(checkpoint["game"], checkpoint["id"], record)
                    line = json.dumps(row, ensure_ascii=False)
                    print(line, file=stream, flush=True)
                    if cfg.get("print_steps", True):
                        print(line, flush=True)

                trace = run_checkpoint(agent, environment, checkpoint, judge=judge,
                                       artifact_dir=output / "frames" / f"{index:04d}",
                                       memory_config=cfg.get("memory"),
                                       low_quality_steps=cfg.get("low_quality_steps", 48),
                                       quality_threshold=cfg.get("quality_threshold", 0.32),
                                       require_judge_evidence=cfg.get("require_judge", False),
                                       on_step=on_step)
                traces.append({"index": index, **trace})
                write_json(target, traces)
    return traces


def evaluation_agent(cfg):
    provider = cfg.get("agent_factory")
    return load_callable(provider)(cfg) if provider else load_agent(cfg)


def run_live(cfg, output):
    if not cfg.get("environment", {}).get("type"):
        raise ValueError("Live evaluation requires environment.type")
    if cfg.get("require_judge") and not cfg.get("judge"):
        raise ValueError("Game408-Val evaluation requires a judge configuration")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size == 1:
        traces = evaluate_live(evaluation_agent(cfg), cfg, output)
    else:
        import torch
        import torch.distributed as dist

        if cfg["environment"].get("type", "desktop") == "desktop":
            raise ValueError("Distributed evaluation requires one isolated game environment per worker")
        local_rank = int(os.environ["LOCAL_RANK"])
        if cfg.get("device") != "cpu":
            torch.cuda.set_device(local_rank)
            cfg = cfg | {"device": f"cuda:{local_rank}"}
        owns_group = not dist.is_initialized()
        if owns_group:
            dist.init_process_group("gloo")
        try:
            rank = dist.get_rank()
            shard = evaluate_live(evaluation_agent(cfg), cfg, output, rank, world_size)
            result = [None] * world_size if rank == 0 else None
            dist.gather_object(shard, result, dst=0)
            if rank != 0:
                return None
            traces = sorted((trace for part in result for trace in part), key=lambda trace: trace["index"])
            write_json(output / "traces.json", traces)
            with (output / "steps.jsonl").open("w", encoding="utf-8") as stream:
                for trace in traces:
                    for record in trace["actions"]:
                        row = step_summary(trace["game"], trace["checkpoint"], record)
                        print(json.dumps(row, ensure_ascii=False), file=stream)
        finally:
            if owns_group:
                dist.destroy_process_group()
    report = summarize_runs(traces)
    if cfg.get("require_judge") and report["actions"] and report["efficiency_percent"] is None:
        raise ValueError("Game408-Val evaluation requires effectiveness labels for each action")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="?", help="JSON file of recorded checkpoint outcomes")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("offline", "live"))
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--base-model")
    parser.add_argument("--data")
    parser.add_argument("--split")
    parser.add_argument("--game", help="Game ID for live evaluation")
    parser.add_argument("--checkpoint", help="Checkpoint ID for live evaluation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.traces:
        if args.config or args.mode:
            parser.error("Use either a trace file or model evaluation options")
        metrics = summarize_runs(read_config(args.traces))
    else:
        cfg = read_config(args.config) if args.config else {}
        for key in ("mode", "model", "adapter", "base_model", "data", "split", "game", "checkpoint", "limit", "output_dir"):
            value = getattr(args, key)
            if value is not None:
                cfg[key] = value
        if not (cfg.get("model") or cfg.get("agent_factory")):
            parser.error("A model or agent_factory is required")
        mode = cfg.get("mode", "offline")
        if mode not in ("offline", "live"):
            parser.error("mode must be offline or live")
        output = Path(cfg.get("output_dir", "runs/evaluation"))
        if mode == "offline":
            metrics, predictions = evaluate_offline(evaluation_agent(cfg), cfg)
            write_json(output / "predictions.json", predictions)
        else:
            metrics = run_live(cfg, output)
            if metrics is None:
                return
        write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
