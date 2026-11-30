import json
import sys
import time
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from evaluation.adapters import GraphEnvironment
from evaluation.judge import CRITERIA, action_match, required_parameters, validate_judgment
from evaluation.metrics import summarize_runs
from evaluation.rollout import Episode, resolve_asset, run_checkpoint
from evaluation.run import evaluate_live, load_checkpoints
from models.gamehunter import ContextBudgetError, InferenceAssets, fit_live_prefix, parse_output, snapshot_live_context
from training.dataset import DatasetSource, Decision
from training.objectives import distill_job, grpo_jobs, job_loss, log_group_buckets, opd_batch_metrics, prepare_group, supervised_job
from training.train import (
    TeacherRouter, check_online_inputs, curriculum, fixed_reasoning, game_batches, opd_jobs,
    require_completed_stage, rollout_window, train_grpo, train_opd,
)
from training.verl_backend import completion_logits, split_jobs


TOOLS = json.loads((Path(__file__).resolve().parents[1] / "configs" / "tools.json").read_text(encoding="utf-8"))
CLICK = {"name": "mouse_click", "arguments": {"target": "door"}}


class Manifests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoints = self.root / "checkpoints"
        self.checkpoints.mkdir()
        self.manifest = self.checkpoints / "val.json"
        self.rows = [{"id": "1", "game": game, "goal": "Open the door", "budget": 2, "tools": TOOLS}
                     for game in ("alpha", "beta")]
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")

    def test_assets_resolve_from_manifest_parent(self):
        (self.checkpoints / "frame.png").touch()
        cfg = {"checkpoint_data": str(self.root), "checkpoint_manifest": "checkpoints/val.json"}
        item = load_checkpoints(cfg)[0]
        self.assertEqual(resolve_asset(item, "frame.png"), self.checkpoints / "frame.png")
        (self.root / "shared.png").touch()
        cfg["checkpoint_asset_subdir"] = ""
        item = load_checkpoints(cfg)[0]
        self.assertEqual(resolve_asset(item, "shared.png"), self.root / "shared.png")

    def test_hub_assets_use_the_manifest_revision(self):
        calls = []
        checksum = "a" * 40

        def download(repo, filename, **kwargs):
            calls.append((filename, kwargs["revision"]))
            return str(self.root / "snapshots" / checksum / filename)

        fake_hub = SimpleNamespace(hf_hub_download=download)
        with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            source = DatasetSource("org/game-data", revision="main", subdir="")
            source.file("checkpoints/val.json")
            source.file("checkpoints/frame.png")
        self.assertEqual(calls, [("checkpoints/val.json", "main"), ("checkpoints/frame.png", checksum)])

    def test_workers_cannot_share_a_desktop_controller(self):
        cfg = {"checkpoint_manifest": str(self.manifest),
               "environment": {"type": "desktop_bridge", "desktop_port": 8776}}
        with self.assertRaisesRegex(ValueError, "shared by multiple"):
            evaluate_live(None, cfg, self.root, rank=0, world_size=2)


class ActionContracts(unittest.TestCase):
    def test_fenced_teacher_reasoning_hides_the_reference_decision(self):
        body = {"reasoning": {"evidence": "The key fits", "decision": CLICK}, "action": CLICK}
        raw = "```json\n" + json.dumps(body) + "\n```\n<tool_call>" + json.dumps(CLICK) + "</tool_call>"
        reasoning, reference = parse_output(raw, TOOLS)
        self.assertEqual(reference, CLICK)
        self.assertEqual(json.loads(fixed_reasoning(reasoning)), {"reasoning": {"evidence": "The key fits"}})
        reasoning, reference = parse_output("```json\n" + json.dumps(body) + "\n```", TOOLS)
        self.assertEqual(reference, CLICK)
        self.assertEqual(json.loads(fixed_reasoning(reasoning)), {"evidence": "The key fits"})
        self.assertEqual(fixed_reasoning(json.dumps({"action": CLICK})), "")

    def test_grpo_reward_only_uses_the_references_key_parameters(self):
        candidate = {"name": "mouse_click", "arguments": {"target": "wooden door"}}

        def evaluator(*_):
            return {"compatible": True, "correct": True, "parameter_scores": {"target": 0.8, "irrelevant": 0.1}}

        result = action_match(candidate, CLICK, {}, evaluator, required=required_parameters(TOOLS, CLICK))
        self.assertEqual(result, (0.8, True))

    def test_parser_rejects_non_object_json(self):
        for value in (None, ["action"], 5, [CLICK]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_output(json.dumps(value), TOOLS)

    def test_required_action_parameters_have_scores(self):
        reference = {"name": "mouse_drag", "arguments": {"source": "card", "target": "reader"}}
        args = {"source": "card", "target": "tray"}
        def evaluator(*_):
            return {"compatible": True, "correct": False, "parameter_scores": {"source": 1.0}}

        with self.assertRaisesRegex(ValueError, "target"):
            action_match({"name": "mouse_drag", "arguments": args}, reference, {}, evaluator,
                         required=required_parameters(TOOLS, reference))

    def test_offline_reference_rejects_multiple_calls(self):
        row = Decision("sample", [], TOOLS, {"tool_calls": [CLICK, CLICK]}, (1, 1), "alpha", "", "")
        with self.assertRaisesRegex(ValueError, "one tool call"):
            _ = row.reference

    def test_graph_completes_with_all_objectives(self):
        game = GraphEnvironment()
        state = {"start": "room", "states": {"room": {"objectives": {"goal": True}}}}
        game.reset(state)
        self.assertTrue(game.done())
        state["states"]["room"]["terminal"] = False
        self.assertFalse(game.done())

    def test_action_only_input_and_target_drop_reasoning(self):
        from training.dataset import action

        call = {"type": "function", "function": action(CLICK)}
        user = {"role": "user", "content": "Room"}
        before = {"role": "assistant", "content": "prior reasoning", "tool_calls": [call]}
        result = {"role": "tool", "content": "Door opened"}
        target = {"role": "assistant", "content": "new reasoning", "tool_calls": [call]}
        item = SimpleNamespace(context=[user, before, result], tools=TOOLS, target=target, weights=(1.0, 1.0))

        class Tokens:
            def cpu(self):
                return self

        class Agent:
            def prefix(self, context, tools, resolve):
                self.context = context
                return {}

            def target_tokens(self, context, tools, target, weights):
                self.target, self.weights = target, weights
                return Tokens(), None

        agent = Agent()
        supervised_job(agent, item, None, 1.0, omit_reasoning=True)
        self.assertEqual(agent.context[1]["content"], "")
        self.assertEqual(agent.context[2], result)
        self.assertEqual(agent.target["content"], "")
        self.assertEqual(agent.weights, (0.0, 1.0))


class EvidenceTrace(unittest.TestCase):
    def test_consecutive_scripted_fragments_are_excluded_from_scored_steps(self):
        class Environment:
            def reset(self, checkpoint):
                self.phase = 0
                return self.observe()

            def observe(self):
                return {"state": str(self.phase)}

            def advance_scripted(self, observation):
                if self.phase in (0, 1, 3, 4):
                    self.phase += 1
                    return self.observe()
                return None

            def step(self, call, observation):
                self.phase += 1
                return {"feedback": ""}

            def objectives(self):
                return {"door": self.done()}

            def done(self):
                return self.phase == 5

        class Agent:
            def prefix(self, context, tools, resolve):
                return None

            def generate(self, prefix):
                yield json.dumps(CLICK)

            def decode(self, tokens):
                return tokens

        seen = []

        def judge(evidence, action, rubric):
            seen.append(evidence["state"])
            return {"scores": dict.fromkeys(CRITERIA, 5)}

        checkpoint = {"game": "game", "id": "1", "goal": "Open the door", "budget": 8, "tools": TOOLS}
        trace = run_checkpoint(Agent(), Environment(), checkpoint, judge=judge)
        self.assertEqual(seen, ["2"])
        self.assertEqual(trace["stopped_at_step"], 1)
        self.assertEqual(trace["stop_reason"], "environment_terminal")

    def test_judge_trace_and_memory_keep_frames_when_the_environment_reuses_a_buffer(self):
        from evaluation.judge import CRITERIA

        class Environment:
            def __init__(self, frame):
                self.frame = frame
                self.colors = iter(("blue", "green"))

            def reset(self, checkpoint):
                return self.observe()

            def observe(self):
                return {"frame": self.frame, "frames": [self.frame]}

            def step(self, call, observation):
                self.assert_original(observation["frame"])
                color = next(self.colors)
                if isinstance(self.frame, Path):
                    Image.new("RGB", (2, 2), color).save(self.frame)
                else:
                    self.frame.paste(color, (0, 0, 2, 2))
                return {"feedback": "changed"}

        checkpoint = {"game": "game", "id": "1", "goal": "Open the door", "budget": 2, "tools": TOOLS}
        for reuse_file in (False, True):
            with self.subTest(reuse_file=reuse_file), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                original = Image.new("RGB", (2, 2), "red")
                if reuse_file:
                    file = directory / "live.png"
                    original.save(file)
                    original = file
                judged = []
                def judge(evidence, action, rubric):
                    judged.append(evidence["frame"].getpixel((0, 0)))
                    return {"scores": dict.fromkeys(CRITERIA, 0)}

                environment = Environment(original)
                environment.assert_original = lambda frame: self.assertIs(frame, original)
                episode = Episode(environment, checkpoint, judge=judge, artifact_dir=directory / "frames")
                records = []
                for _ in range(2):
                    _, evidence = episode.build_context()
                    records.append(episode.apply(json.dumps(CLICK), time.perf_counter(), evidence))
                self.assertEqual(judged, [(255, 0, 0), (0, 0, 255)])
                for record, color in zip(records, judged):
                    with Image.open(record["evidence"]["frame"]) as image:
                        self.assertEqual(image.getpixel((0, 0)), color)
                episode.memory.search("door", {}, 2)
                with Image.open(episode.memory.image("1")) as previous:
                    self.assertEqual(previous.getpixel((0, 0)), (0, 0, 255))

    def test_keeps_frame_sequence_and_reuses_saved_paths(self):
        class Environment:
            def __init__(self):
                self.frame = Image.new("RGB", (2, 2))
                self.frames = [self.frame]

            def reset(self, checkpoint):
                return self.observe()

            def observe(self):
                return {"frame": self.frame, "frames": self.frames}

            def done(self):
                return False

            def step(self, call, observation):
                self.frames = [Image.new("RGB", (2, 2), color) for color in ("red", "blue")]
                self.frame = self.frames[-1]
                return {"feedback": "changed", "capture_stop": "stable", "coordinates": {},
                        "captures": list(enumerate(self.frames, 1)), "action_started_at": time.perf_counter()}

        checkpoint = {"game": "game", "id": "1", "goal": "Open the door", "budget": 2, "tools": TOOLS}
        with tempfile.TemporaryDirectory() as directory:
            episode = Episode(Environment(), checkpoint, artifact_dir=directory)
            _, evidence = episode.build_context()
            first = episode.apply(json.dumps(CLICK), time.perf_counter(), evidence)
            _, evidence = episode.build_context()
            second = episode.apply(json.dumps(CLICK), time.perf_counter(), evidence)
            paths = [entry["frame"] for entry in first["post_action_frames"]]
            self.assertEqual(second["evidence"]["frames"], paths)
            self.assertEqual(second["evidence"]["frame"], paths[-1])
            self.assertTrue(all(Path(path).is_file() for path in paths))

    def test_memory_image_uses_observation_after_script(self):
        class Environment:
            def reset(self, checkpoint):
                self.frame = Image.new("RGB", (2, 2))
                return self.observe()

            def observe(self):
                return {"frame": self.frame}

            def done(self):
                return False

            def advance_scripted(self, observation):
                if self.frame.getpixel((0, 0)) != (255, 0, 0):
                    return None
                self.frame = Image.new("RGB", (2, 2), "blue")
                return self.observe()

            def step(self, call, observation):
                self.frame = Image.new("RGB", (2, 2), "red")
                return {"feedback": "", "captures": [(1, self.frame)], "capture_stop": "stable",
                        "coordinates": {}}

        checkpoint = {"game": "game", "id": "1", "goal": "Open the door", "budget": 2, "tools": TOOLS}
        with tempfile.TemporaryDirectory() as directory:
            episode = Episode(Environment(), checkpoint, artifact_dir=directory)
            _, evidence = episode.build_context()
            record = episode.apply(json.dumps(CLICK), time.perf_counter(), evidence)
            episode.memory.search("door", {}, 1)
            with Image.open(episode.memory.image("1")) as observation:
                self.assertEqual(observation.getpixel((0, 0)), (0, 0, 255))
            with Image.open(record["post_action_frames"][0]["frame"]) as capture:
                self.assertEqual(capture.getpixel((0, 0)), (255, 0, 0))


class TrainingProtocol(unittest.TestCase):
    def test_online_preflight_checks_graph_stage_routes_and_callbacks(self):
        cfg = {"stage": "opd", "environment": {"type": "graph"}, "judge": "checks:judge",
               "opd_grouping": "topk_sampled_tail", "teacher_device": "cuda:0",
               "teachers": {"alpha": {"early": "org/early"}}}
        checkpoint = {"game": "alpha", "stage": "early", "states": {"one": {}, "two": {"stage": "late"}}}
        with (patch("training.train.curriculum", return_value=[[checkpoint]]),
              patch("training.train.load_callable") as load):
            with self.assertRaisesRegex(ValueError, "No teacher configured.*late"):
                check_online_inputs(cfg)
            cfg["teachers"]["alpha"]["late"] = {"model": "org/late", "device": "cuda:7"}
            result = check_online_inputs(cfg)
            self.assertEqual(result, {"checkpoints": 1, "teacher_stage_routes": 2,
                                      "teacher_devices": ["cuda:0", "cuda:7"]})
            self.assertEqual([call.args[0] for call in load.call_args_list], ["checks:judge"] * 2)

    def test_eight_rank_job_distribution_preserves_global_weight(self):
        jobs = [{"weight": 1 / 5, "id": index} for index in range(5)]
        shards = split_jobs(jobs, 8)
        self.assertEqual([len(shard) for shard in shards], [1] * 8)
        self.assertEqual(sum(shard[0]["weight"] for shard in shards) / 8, 1)
        self.assertEqual([shard[0]["id"] for shard in shards if shard[0]["weight"]], list(range(5)))

    def test_stage_teacher_mapping_loads_and_freezes_the_selected_weights(self):
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as directory:
            mapping = Path(directory) / "teachers.json"
            mapping.write_text(json.dumps({"alpha": {
                "early": "weights/early", "late": {"model": "Qwen/Qwen3.5-4B", "adapter": "weights/late"},
            }}), encoding="utf-8")
            router = TeacherRouter({"teachers": str(mapping), "teacher_device": "cpu", "max_context": 1024})
            early, late = Mock(), Mock()
            assets = InferenceAssets("base", None, None, None, "processor", None, False)
            with (patch("training.train.resolve_inference_assets", return_value=assets),
                  patch("training.train.load_agent", side_effect=[early, late]) as load):
                self.assertIs(router.select("alpha", "early"), early)
                self.assertIs(router.select("alpha", "early"), early)
                self.assertIs(router.select("alpha", "late"), late)
                with self.assertRaisesRegex(ValueError, "No teacher configured"):
                    router.select("alpha", "missing")
            self.assertEqual(load.call_count, 2)
            self.assertEqual(load.call_args_list[0].args[0]["model"], "weights/early")
            self.assertEqual(load.call_args_list[1].args[0]["adapter"], "weights/late")
            self.assertEqual(load.call_args_list[1].args[0]["device"], "cpu")
            self.assertEqual(load.call_args_list[1].args[0]["max_context"], 1024)
            early.model.requires_grad_.assert_called_once_with(False)
            late.model.requires_grad_.assert_called_once_with(False)

    def test_six_teacher_adapters_share_one_base_and_keep_stage_formatters(self):
        from unittest.mock import Mock

        first_base = Mock()
        mapping = {f"game{i}": {"stage": {"model": "org/base", "adapter": f"org/adapter{i}"}}
                   for i in range(7)}
        router = TeacherRouter({"teachers": mapping, "teacher_device": "cuda:0"})

        def assets(cfg):
            return InferenceAssets(cfg["model"], "base-revision", cfg["adapter"], None, cfg["adapter"], None, True)

        def load(cfg, *, shared_model, **kwargs):
            return SimpleNamespace(model=shared_model or first_base, processor=cfg["adapter"])

        with (patch("training.train.resolve_inference_assets", side_effect=assets),
              patch("training.train.load_agent", side_effect=load) as loader):
            for index in range(6):
                agent = router.select(f"game{index}", "stage")
                self.assertEqual(agent.processor, f"org/adapter{index}")
                self.assertIs(agent.model, first_base)
            revisited = router.select("game0", "stage")
            self.assertEqual(loader.call_count, 6)
            self.assertIsNone(loader.call_args_list[0].kwargs["shared_model"])
            self.assertTrue(all(call.kwargs["shared_model"] is first_base for call in loader.call_args_list[1:]))
            first_base.set_adapter.assert_called_with("teacher_1")
            router.select("game6", "stage")
            first_base.delete_adapter.assert_called_once_with("teacher_2")
            first_base.requires_grad_.assert_called_with(False)
            self.assertIs(router.select("game0", "stage"), revisited)

    def test_full_teacher_backbones_can_be_parked_and_recalled(self):
        from unittest.mock import Mock

        mapping = {f"game{i}": {"stage": f"org/model{i}"} for i in range(6)}
        router = TeacherRouter({"stage": "opd", "parallel_games": 6, "teachers": mapping,
                                "teacher_device": "cuda:0"})

        def assets(cfg):
            return InferenceAssets(cfg["model"], None, None, None, cfg["model"], None, False)

        def load(cfg, **kwargs):
            return SimpleNamespace(model=Mock(), device=cfg["device"])

        with (patch("training.train.resolve_inference_assets", side_effect=assets),
              patch("training.train.load_agent", side_effect=load) as loader):
            teachers = [router.select(f"game{i}", "stage") for i in range(6)]
            for i in range(6):
                self.assertIs(router.select(f"game{i}", "stage"), teachers[i])
            self.assertEqual(loader.call_count, 6)
            for teacher in teachers:
                teacher.model.to.assert_any_call("cpu")
                teacher.model.to.assert_any_call("cuda:0")

    def test_grpo_updates_each_batch_and_checks_every_teacher_action(self):
        class Environment(GraphEnvironment):
            def step(self, call, observation):
                events.append("execute")
                if fail and events.count("execute") == 2:
                    raise ValueError("Invalid coordinates")
                return super().step(call, observation)

        class Teacher:
            max_new_tokens = 16

            def prefix(self, *args, **kwargs):
                return None

            def generate(self, prefix):
                yield None

            def decode(self, tokens):
                return json.dumps({"reasoning": "Open the door", "action": CLICK})

        def edge_to(key):
            return [{"action": CLICK, "next": key}]

        checkpoint = {
            "game": "alpha", "id": "1", "goal": "Open the door", "tools": TOOLS, "budget": 3,
            "start": "first", "states": {
                "first": {"objectives": {"door": False}, "edges": edge_to("second")},
                "second": {"objectives": {"door": False}, "edges": edge_to("third")},
                "third": {"objectives": {"door": True}},
            },
        }
        cfg = {"action_evaluator": "score", "verify_teacher_action": "verify",
               "environment": {}, "batch_size": 1}
        trainer = SimpleNamespace(cfg=cfg, agent=None, reached_limit=lambda: False)

        def callback(name):
            return (lambda *_: CLICK) if name == "verify" else None

        def sample(*args, **kwargs):
            events.append("sample")

        def update(_trainer, groups):
            self.assertEqual(len(groups), 1)
            events.append("update")

        for fail in (False, True):
            events = []
            with (
                self.subTest(fail=fail),
                patch("training.train.load_callable", side_effect=callback),
                patch("training.train.TeacherRouter.select", return_value=Teacher()),
                patch("training.train.managed_environment", return_value=nullcontext(Environment())),
                patch("training.train.curriculum", return_value=[[checkpoint]]),
                patch("training.train.prepare_group", side_effect=sample),
                patch("training.train.update_grpo", side_effect=update),
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "Invalid coordinates"):
                        train_grpo(trainer)
                    self.assertEqual(events, ["sample", "execute", "update", "sample", "execute"])
                else:
                    train_grpo(trainer)
                    self.assertEqual(events, ["sample", "execute", "update"] * 2)

    def test_opd_batches_keep_checkpoints_for_each_game_in_order(self):
        checkpoints = [{"game": game, "id": number} for game, number in (
            ("alpha", 1), ("alpha", 2), ("beta", 1), ("gamma", 1), ("beta", 2),
        )]
        result = list(game_batches(checkpoints, 2))
        self.assertEqual([[item["game"] for item in wave] for wave in result],
                         [["alpha", "beta"], ["gamma", "alpha"], ["beta"]])
        self.assertEqual([item["id"] for wave in result for item in wave if item["game"] == "alpha"], [1, 2])

    def test_curriculum_rejects_game_reassignment_and_incomplete_stage(self):
        checkpoints = [{"game": "alpha", "round": 1, "group": 1},
                       {"game": "alpha", "round": 2, "group": 2}]
        with patch("training.train.load_checkpoints", return_value=checkpoints):
            with self.assertRaisesRegex(ValueError, "more than one curriculum group"):
                curriculum({})
            with self.assertRaisesRegex(ValueError, "Held-out game in online curriculum"):
                curriculum({"held_out_games": ["alpha"]})
        episode = SimpleNamespace(checkpoint={"game": "alpha", "id": "1"},
                                  environment=SimpleNamespace(objectives=lambda: {"door": False}))
        with self.assertRaisesRegex(RuntimeError, "incomplete stage objectives: door"):
            require_completed_stage(episode, {})
        require_completed_stage(episode, {"require_stage_completion": False})

    def test_grpo_candidates_share_natively_prefilled_tool_prefix(self):
        import torch

        class Agent:
            tokenizer = SimpleNamespace(encode=lambda tag, **_: [10 if tag == "<tool_call>" else 11])

            def prefix(self, context, tools, resolve, *, reserve_tokens):
                self.context = context
                self.reserve = reserve_tokens
                return {name: torch.tensor([[value]]) for name, value in
                        (("input_ids", 1), ("attention_mask", 1), ("mm_token_type_ids", 2))}

            def target_tokens(self, *args):
                return torch.tensor([10, 2, 11, 12]), None

            def generate(self, prefix, *, count, temperature, stop_token):
                self.sampling_prefix, self.stop_token = prefix, stop_token
                for token in (2, 3, 2, 3):
                    yield torch.tensor([token, 11])

            def decode(self, tokens):
                if tokens[0] == 2:
                    return json.dumps(CLICK) + "</tool_call>"
                return "new free-form rationale</tool_call>"

            def old_logprobs(self, prefix, tokens, temperature):
                self.scoring_prefix = prefix
                return torch.zeros(tokens.numel())

        agent = Agent()
        cfg = {"temperature": 0.7, "clip": 0.2, "teacher_ce_weight": 0.1, "advantage_epsilon": 1e-6}
        reasoning = "The door is locked"
        with patch("training.objectives.advantages", return_value=[1.0, -1.0, 1.0, -1.0]) as normalize:
            group = prepare_group(agent, [], TOOLS, reasoning, CLICK, None, cfg, None)
        normalize.assert_called_once_with([1.0, 0.0, 1.0, 0.0, 1.0], [True, False, True, False], 1e-6)
        self.assertIs(agent.scoring_prefix, agent.sampling_prefix)
        self.assertIn(reasoning, agent.context[-1]["content"])
        self.assertEqual(agent.reserve, 513)
        self.assertEqual(agent.stop_token, 11)
        jobs = grpo_jobs(group, cfg, 1.0)
        for item in jobs[:-1]:
            self.assertEqual(item["prefix"]["input_ids"].tolist(), [[1, 10]])
            self.assertEqual(item["prefix"]["attention_mask"].tolist(), [[1, 1]])
            self.assertEqual(item["prefix"]["mm_token_type_ids"].tolist(), [[2, 0]])
        self.assertEqual(jobs[-1]["prefix"]["input_ids"].tolist(), [[1]])
        self.assertEqual(jobs[-1]["tokens"].tolist(), [10, 2, 11])

    def test_grpo_positive_clip_and_zero_advantage_have_finite_gradients(self):
        import torch

        for advantage, expected in ((1.0, -1.2), (0.0, 0.0)):
            logits = torch.zeros((1, 2), requires_grad=True)
            loss = job_loss(logits, torch.tensor([0]), {"kind": "grpo", "advantage": advantage,
                            "clip": 0.2, "old": torch.tensor([-200.0]), "temperature": 1.0})
            loss.backward()
            self.assertAlmostEqual(loss.item(), expected)
            self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))


class OPDProtocol(unittest.TestCase):
    def test_memory_calls_count_in_the_sliding_window_and_equal_threshold_continues(self):
        import torch

        class Agent:
            def prefix(self, context, tools, resolve, *, reserve_tokens):
                return {"input_ids": torch.tensor([[21]])}

            def generate(self, prefix, *, temperature):
                yield torch.tensor([42])

            def decode(self, tokens):
                return json.dumps({"name": "memory_search", "arguments": {"query": "door"}})

        qualities = iter([0.8] + [1.0] * 15 + [0.32, 0.99])

        def judge(evidence, action, rubric):
            scores = dict.fromkeys(CRITERIA) | {"action_selection": 5}
            return {"scores": scores, "quality": next(qualities), "teacher_reliable": True}

        checkpoint = {"game": "alpha", "id": "1", "goal": "Look up the door", "tools": TOOLS, "budget": 20,
                      "start": "room", "states": {"room": {"stage": "start", "objectives": {"door": False}}}}
        episode = Episode(GraphEnvironment(), checkpoint, judge)
        decisions, report = rollout_window(Agent(), episode, {}, None)
        self.assertEqual((report["rollout_start_step"], report["end_step"]), (1, 18))
        self.assertEqual((report["free_exploration_steps"], report["window_start_step"]), (18, 3))
        self.assertEqual((report["window_steps"], report["reliable_steps"], len(decisions)), (16, 16, 16))
        self.assertAlmostEqual(report["window_product"], 0.3168)
        self.assertEqual(report["stop_reason"], "quality_trigger")
        for schedule, length in (("full", 16), ("stepwise", 1)):
            with self.subTest(schedule=schedule):
                qualities = iter([1.0] * length)
                episode = Episode(GraphEnvironment(), checkpoint, judge)
                decisions, report = rollout_window(Agent(), episode, {"window_schedule": schedule}, None)
                self.assertEqual((len(decisions), report["free_exploration_steps"]), (length, length))
                self.assertEqual(report["stop_reason"], schedule)

    def test_resident_teacher_runs_first_without_reordering_student_jobs(self):
        alpha = SimpleNamespace(checkpoint={"game": "alpha"}, tools=TOOLS, resolve=None)
        beta = SimpleNamespace(checkpoint={"game": "beta"}, tools=TOOLS, resolve=None)
        windows = [
            [(alpha, ("first", None, "early", None)), (alpha, ("second", None, "late", None)),
             (alpha, ("third", None, "early", None))],
            [(beta, ("fourth", None, "start", None))],
        ]
        selected = []
        def select(*route):
            selected.append(route)
            return route

        def make_job(student, teacher, prefix, context, tools, ids, resolve, cfg, grouping, weight):
            return prefix, teacher, weight

        router = SimpleNamespace(active_route=("alpha", "late"), select=select)
        trainer = SimpleNamespace(agent=None, cfg={})
        with patch("training.train.distill_job", side_effect=make_job):
            jobs = opd_jobs(trainer, router, windows, None)
        self.assertEqual(selected, [("alpha", "late"), ("alpha", "early"), ("beta", "start")])
        self.assertEqual(jobs, [
            ("first", ("alpha", "early"), 1 / 6), ("second", ("alpha", "late"), 1 / 6),
            ("third", ("alpha", "early"), 1 / 6), ("fourth", ("beta", "start"), 1 / 2),
        ])

    def test_teacher_snapshot_survives_overwriting_the_live_screenshot(self):
        pixels = Image.new("RGB", (2, 2), "blue")
        with tempfile.TemporaryDirectory() as directory:
            frame = Path(directory) / "frame.png"
            Image.new("RGB", (2, 2), "red").save(frame)
            original = [{"role": "user", "content": [{"type": "image", "image": frame.name},
                                                    {"type": "image", "image": pixels}]}]
            saved = snapshot_live_context(original, lambda name: Path(directory) / name)
            Image.new("RGB", (2, 2), "black").save(frame)
            pixels.paste("black", (0, 0, 2, 2))
        self.assertEqual([b["image"].getpixel((0, 0)) for b in saved[0]["content"]],
                         [(255, 0, 0), (0, 0, 255)])

    def test_context_budget_keeps_current_view_recalled_image_and_history(self):
        import torch

        class Agent:
            def prefix(self, context, tools, resolve, *, reserve_tokens):
                self.tools, self.reserve = tools, reserve_tokens
                pictures = [block for block in context[-1]["content"] if block["type"] == "image"]
                if sum(min(block.get("max_side") or 1024, 1024) for block in pictures) + reserve_tokens > 1700:
                    raise ContextBudgetError("Prompt exceeds budget")
                return {"input_ids": torch.tensor([[1]])}

        colors = ("red", "green", "blue", "white", "black")
        frames = [Image.new("RGB", (2, 2), color) for color in colors]
        recalled = Image.new("RGB", (2, 2), "yellow")
        obs = {"frame": frames[-1], "frames": frames, "memory_image": recalled, "stage": "late",
               "state": "Door locked.", "policy_image_max_side": 1024}
        checkpoint = {"game": "alpha", "id": "1", "goal": "Open the door", "budget": 3, "tools": TOOLS,
                      "starting_context": "The caretaker left a note."}
        environment = SimpleNamespace(reset=lambda _: obs)
        episode = Episode(environment, checkpoint)
        episode.memory.append({"stage": "early", "state": "Hall", "reasoning": "Inspect the key.",
                               "action": CLICK, "feedback": "Found the key.", "next_state": "Door locked."}, None)
        context, evidence = episode.build_context()
        agent = Agent()
        _, fitted = fit_live_prefix(agent, context, TOOLS, None, 512)
        blocks = fitted[-1]["content"]
        self.assertEqual([block["image"] for block in blocks if block["type"] == "image"], [frames[-1], recalled])
        self.assertEqual([block["max_side"] for block in blocks if block["type"] == "image"], [512, 512])
        self.assertIn("Current stage: late", blocks[-1]["text"])
        self.assertIn("Found the key.", blocks[-1]["text"])
        self.assertIn("The caretaker left a note.", blocks[-1]["text"])
        self.assertEqual(evidence["frames"], frames)
        self.assertIs(agent.tools, TOOLS)
        self.assertEqual(agent.reserve, 512)

    def test_opd_sampled_token_receives_its_own_tail_group(self):
        import torch

        class Teacher:
            tokenizer = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1, "c": 2, "d": 3})

            def prefix(self, context, tools, resolve, *, reserve_tokens):
                self.reserve = reserve_tokens
                return {"input_ids": torch.tensor([[10, 11, 12]])}

            def logits(self, prefix, tokens):
                return torch.tensor([[0.7, 0.1, 0.01, 0.19]]).log().repeat(2, 1)

        teacher = Teacher()
        teacher.torch = torch
        ids = torch.tensor([2, 0])
        prefix = {"input_ids": torch.tensor([[5, 6]])}
        logits = torch.tensor([[0.7, 0.01, 0.1, 0.19]]).log().repeat(2, 1).requires_grad_()
        cfg = {"opd_grouping": "topk_sampled_tail", "opd_top_k": 1}
        spec = distill_job(teacher, teacher, prefix, [], [], ids, None, cfg, None, 1.0)
        self.assertEqual(teacher.reserve, 2)
        self.assertEqual(spec["duplicate_last"].tolist(), [False, True])
        torch.testing.assert_close(spec["teacher_log_probs"].exp().sum(-1), torch.ones(2))
        loss = job_loss(logits, ids, spec)
        loss.backward()
        self.assertGreater(loss.item(), 0.01)
        self.assertGreater(logits.grad[0, 2].item(), 0.0)
        torch.testing.assert_close(logits.grad[1], torch.zeros(4), atol=1e-7, rtol=0)
        metrics = opd_batch_metrics([spec])
        self.assertAlmostEqual(metrics["opd_teacher_mass_at_1"], 0.7, places=6)
        self.assertEqual(metrics["opd_sampled_outside_teacher_topk_fraction"], 0.5)
        self.assertEqual(metrics["opd_max_teacher_prompt_tokens"], 3)

    def test_completion_logits_predicts_first_through_last_from_prior_tokens(self):
        import torch

        class Model:
            def __call__(self, input_ids, attention_mask, mm_token_type_ids, use_cache, logits_to_keep):
                self.inputs = input_ids
                self.attention = attention_mask
                self.types = mm_token_type_ids
                return SimpleNamespace(logits=input_ids[:, -logits_to_keep:, None].float())

        tokens = torch.tensor([21, 22, 23, 24])
        for prompt in ([10, 11], [10, 11, 12, 13]):
            model = Model()
            prefix = {"input_ids": torch.tensor([prompt]),
                      "attention_mask": torch.ones((1, len(prompt)), dtype=torch.long),
                      "mm_token_type_ids": torch.ones((1, len(prompt)), dtype=torch.long)}
            predictions = completion_logits(model, prefix, tokens)
            self.assertEqual(predictions[:, 0].tolist(), [prompt[-1], 21, 22, 23])
            self.assertEqual(model.inputs.tolist(), [[*prompt, 21, 22, 23]])
            self.assertEqual(model.types.tolist(), [[1] * len(prompt) + [0, 0, 0]])
            self.assertEqual(model.attention.shape, model.inputs.shape)

    def test_grouped_kl_corrects_extremely_unlikely_tokens(self):
        import math
        import torch

        teacher_logits = torch.tensor([[0.0, 0.0, -1000.0], [0.0, 0.0, -1000.0]])
        student_logits = torch.tensor([[0.0, -1000.0, -1000.0], [-1000.0, 0.0, -1000.0]], requires_grad=True)
        groups = torch.tensor([[0, 2, 0], [2, 0, 0]])
        teacher = log_group_buckets(teacher_logits, groups, 3)
        self.assertTrue(torch.isneginf(teacher[:, 1]).all())
        spec = {"kind": "opd_groups", "vocab_size": 3, "group_ids": groups, "teacher_log_probs": teacher}
        loss = job_loss(student_logits, torch.tensor([0, 1]), spec)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 500 - math.log(2), places=4)
        torch.testing.assert_close(student_logits.grad, torch.tensor([[0.25, -0.25, 0.0], [-0.25, 0.25, 0.0]]))

    def test_grouped_kl_keeps_small_probability_differences(self):
        import torch

        teacher_logits = torch.tensor([[1.0, 0.0]])
        student_logits = torch.tensor([[1.0001, 0.0]], requires_grad=True)
        teacher = teacher_logits.log_softmax(-1)
        spec = {"kind": "opd_topk_tail", "vocab_size": 2, "group_ids": torch.tensor([[0]]),
                "teacher_log_probs": teacher}
        loss = job_loss(student_logits, torch.tensor([0]), spec)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)
        self.assertAlmostEqual(loss.item() * 1e9, 0.983, places=2)
        self.assertGreater(student_logits.grad[0, 0].item(), 0.0)

    def test_opd_reuses_rollout_prefixes_routes_each_step_and_averages_games(self):
        import torch

        class Agent:
            def prefix(self, context, tools, resolve, *, reserve_tokens):
                identifier = len(samples) + 1
                prefix = {"input_ids": torch.tensor([[identifier]])}
                samples[identifier] = prefix
                return prefix

            def generate(self, prefix, *, temperature):
                yield torch.tensor([prefix["input_ids"].item(), 42])

            def decode(self, tokens):
                return json.dumps({"reasoning": "Open the door", "action": CLICK})

        def make_checkpoint(game, sequence):
            states = {}
            for state, stage, following in sequence:
                entry = {"stage": stage, "observation": state, "objectives": {"door": following is None}}
                if following:
                    entry["edges"] = [{"action": CLICK, "next": following}]
                states[state] = entry
            return {"game": game, "id": "1", "goal": "Open the door", "tools": TOOLS,
                    "budget": len(sequence) - 1, "start": sequence[0][0], "states": states}

        alpha = make_checkpoint("alpha", [
            ("one", "early", "two"), ("two", "late", "three"), ("three", "late", "four"),
            ("four", "late", "done"), ("done", "late", None),
        ])
        beta = make_checkpoint("beta", [("one", "early", "done"), ("done", "early", None)])
        beta["states"]["done"]["objectives"]["door"] = False
        visited, samples, updates = [], {}, []
        reports = []

        def judge(evidence, action, rubric):
            state = evidence["state"]
            visited.append((evidence["game"], state, evidence["stage"]))
            scores = dict.fromkeys(CRITERIA) | {"action_selection": 5}
            quality = 0.5 if state in ("two", "three") else 1.0
            return {"scores": scores, "quality": quality, "teacher_reliable": state != "two",
                    "evidence": {"action_selection": "Door is visible."}}

        def teacher_context(context, evidence, checkpoint):
            context.append({"role": "user", "content": evidence["state"]})
            evidence["stage"] = "changed in callback"
            return context

        def distill(student, teacher, prefix, context, tools, ids, resolve, cfg, grouping, weight):
            self.assertIs(prefix, samples[ids[0].item()])
            self.assertEqual(ids[1].item(), 42)
            return teacher, context[-1]["content"], weight

        cfg = {"judge": "judge:score", "teacher_context": "teacher:context", "opd_grouping": "verl_topk_tail",
               "parallel_games": 2, "environment": {"type": "graph"}}
        def record_opd_windows(windows, updated):
            self.assertTrue(updated)
            reports.extend(windows)

        trainer = SimpleNamespace(cfg=cfg, agent=Agent(), update=updates.append, reached_limit=lambda: False,
                                  record_opd_windows=record_opd_windows)
        with (
            patch("training.train.build_judge", return_value=judge),
            patch("training.train.load_callable", return_value=teacher_context),
            patch("training.train.curriculum", return_value=[[alpha, beta]]),
            patch("training.train.TeacherRouter.select", side_effect=lambda game, stage: (game, stage)),
            patch("training.train.distill_job", side_effect=distill),
        ):
            with self.assertRaisesRegex(RuntimeError, "beta/1: incomplete"):
                train_opd(trainer)
        self.assertEqual(visited, [("alpha", "one", "early"), ("alpha", "two", "late"),
                                   ("alpha", "three", "late"), ("beta", "one", "early"),
                                   ("alpha", "four", "late")])
        self.assertEqual(updates, [
            [(("alpha", "early"), "one", 0.25), (("alpha", "late"), "three", 0.25),
             (("beta", "early"), "one", 0.5)],
            [(("alpha", "late"), "four", 1.0)],
        ])
        self.assertEqual([(row["game"], row["stop_reason"], row["reliable_steps"]) for row in reports],
                         [("alpha", "quality_trigger", 2), ("beta", "budget", 1),
                          ("alpha", "environment_terminal", 1)])


class CompletionMetrics(unittest.TestCase):
    def test_step_quality_averages_all_scored_decisions(self):
        action = {"effective": False, "latency_seconds": None}
        result = summarize_runs([
            {"game": "alpha", "objectives": [True], "actions": [
                action | {"quality": 0},
                action | {"judge": {"quality": 0.5, "scores": dict.fromkeys(CRITERIA)}},
                action,
            ]},
            {"game": "beta", "objectives": [False], "actions": [
                action | {"judge": {"scores": dict.fromkeys(CRITERIA, 5)}},
            ]},
        ])
        self.assertEqual(result["scored_steps"], 3)
        self.assertEqual(result["mean_step_quality"], 0.5)
        self.assertEqual(result["action_percent"], 100.0)

    def test_one_achievement_per_game_and_each_checkpoint_objective(self):
        result = summarize_runs([
            {"game": "alpha", "objectives": [True], "achievements": {"seal": True, "journal": False}, "actions": []},
            {"game": "alpha", "objectives": [False], "achievements": {"seal": False}, "actions": []},
            {"game": "beta", "objectives": [True], "achievements": {"seal": False}, "actions": []},
        ])
        self.assertEqual(result["score_percent"], 50.0)

    def test_game408_scores_require_evidence_for_scored_criteria(self):
        scores = dict.fromkeys(CRITERIA)
        scores["action_selection"] = 0
        with self.assertRaisesRegex(ValueError, "action_selection: scored criterion requires"):
            validate_judgment({"scores": scores}, require_evidence=True)
        cited = {"action_selection": ["Current frame shows a locked door."]}
        verdict = validate_judgment({"scores": scores, "evidence": cited}, require_evidence=True)
        self.assertEqual(verdict["evidence"], cited)


class ExecutionTiming(unittest.TestCase):
    def test_bridge_actions_use_the_desktop_clock_across_an_invalid_decision(self):
        class Environment(GraphEnvironment):
            def step(self, call, observation):
                self.count = getattr(self, "count", 0) + 1
                return {"feedback": "", "action_started_at": time.perf_counter(),
                        "action_source_timestamp": self.count * 2.5}

        class Agent:
            def prefix(self, *args):
                self.count = getattr(self, "count", 0) + 1
                return self.count

            def generate(self, prefix):
                yield prefix

            def decode(self, token):
                return "invalid" if token == 2 else json.dumps(CLICK)

        checkpoint = {"game": "game", "id": "trial", "goal": "Open the door", "budget": 3, "tools": TOOLS,
                      "start": "room", "states": {"room": {"objectives": {"goal": False}}}}
        emitted = []
        trace = run_checkpoint(Agent(), Environment(), checkpoint, on_step=emitted.append)
        self.assertEqual(trace["actions"][0]["step_interval_seconds"], 2.5)
        self.assertIsNone(trace["actions"][1]["step_interval_seconds"])
        self.assertIsNone(trace["actions"][1]["latency_seconds"])
        self.assertIsNone(trace["actions"][-1]["step_interval_seconds"])
        self.assertEqual([row["step"] for row in emitted], [1, 2, 3])
        self.assertEqual(emitted[-1]["stop_reason"], "budget")
        report = summarize_runs([trace])
        self.assertEqual((report["actions"], report["actions_with_latency"]), (3, 2))


if __name__ == "__main__":
    unittest.main()
