import base64
import io
import json
import tempfile
import time
import unittest
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evaluation import providers
from evaluation.adapters import DesktopEnvironment
from evaluation.judge import CRITERIA
from evaluation.memory import EpisodeMemory
from evaluation.rollout import Episode, run_checkpoint
from evaluation.run import evaluate_offline


TOOLS = json.loads((Path(__file__).resolve().parents[1] / "configs" / "tools.json").read_text(encoding="utf-8"))
CLICK = {"name": "mouse_click", "arguments": {"target": "door"}}


@contextmanager
def patch_live_requests(transport):
    seams = {
        "agent": "models.gamehunter.request_agent_action",
        "grounder": "evaluation.desktop.request_grounding",
        "objective_checker": "evaluation.desktop.request_objectives",
        "judge": "evaluation.judge.request_judgment",
        "action_evaluator": "evaluation.judge.request_action_scores",
    }
    with ExitStack() as stack:
        for operation, seam in seams.items():
            stack.enter_context(patch(seam, side_effect=partial(transport, operation)))
        yield


def pixel(payload, image_id):
    encoded = payload["images"][image_id]["data_url"].split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        return image.getpixel((0, 0))


class ProviderCallbacks(unittest.TestCase):
    def test_coordinates_use_original_frame_and_stay_in_bounds(self):
        frame = Image.new("RGB", (20, 10), "blue")
        drag = {"name": "mouse_drag", "arguments": {"source": "key", "target": "door"}}

        def transport(operation, prompt, payload):
            self.assertEqual((operation, prompt), ("grounder", ""))
            identifier = payload["inputs"]["frame"]
            self.assertEqual(payload["inputs"]["coordinate_fields"], ["source", "target"])
            self.assertEqual((payload["images"][identifier]["width"], payload["images"][identifier]["height"]), (20, 10))
            self.assertEqual(pixel(payload, identifier), (0, 0, 255))
            return '```JSON\r\n{"source":[0,0],"target":[19,9]}\r\n```'

        with patch("evaluation.desktop.request_grounding", side_effect=partial(transport, "grounder")):
            self.assertEqual(providers.grounder(frame, drag, {}), {"source": [0, 0], "target": [19, 9]})
        with patch("evaluation.desktop.request_grounding", return_value={"target": [20, 0]}):
            with self.assertRaisesRegex(providers.ProviderResponseError, "inside the captured"):
                providers.grounder(frame, CLICK, {})

    def test_grounding_protocol_error_does_not_grade_the_student(self):
        frame = Image.new("RGB", (8, 8), "gray")

        class Environment:
            def reset(self, checkpoint):
                return self.observe()

            def observe(self):
                return {"frame": frame}

            def step(self, call, observation):
                providers.grounder(observation["frame"], call, {})
                return {"feedback": "clicked"}

        checkpoint = {"game": "demo", "id": "1", "goal": "Open the door", "budget": 1, "tools": TOOLS}
        episode = Episode(Environment(), checkpoint)
        _, evidence = episode.build_context()
        with patch("evaluation.desktop.request_grounding", side_effect=ValueError("invalid API envelope")):
            with self.assertRaisesRegex(providers.ProviderResponseError, "grounder API failed"):
                episode.apply(json.dumps(CLICK), time.perf_counter(), evidence)
        self.assertEqual(len(episode.memory), 0)
        with patch("evaluation.desktop.request_grounding", return_value={"unresolved": True}):
            result = episode.apply(json.dumps(CLICK), time.perf_counter(), evidence)
        self.assertFalse(result["effective"])
        self.assertIn("could not identify", result["feedback"])

    def test_desktop_preserves_achievements_after_the_screen_changes(self):
        frame = Image.new("RGB", (2, 2), "red")
        response = {"objectives": {"stage": False}, "achievements": {"seal": True}}
        later = {"objectives": {"stage": False}, "achievements": {"seal": False}}
        environment = DesktopEnvironment({"objective_checker": "evaluation.desktop:objective_checker"})
        checkpoint = {"game": "demo", "id": "1", "goal": "Open the door", "window_title": "Demo"}
        with patch("evaluation.desktop.DesktopController") as controller:
            controller.return_value.attach.return_value = frame
            environment.check = lambda *args: response
            environment.reset(checkpoint)
            environment.check = lambda *args: later
            environment._observe_frames([frame])
            self.assertEqual(environment.achievements(), {"seal": True})
            environment.close()
            environment.reset(checkpoint | {"game": "other"})
            self.assertEqual(environment.achievements(), {"seal": False})
            environment.close()

    def test_reference_action_must_match_the_active_tool_schema(self):
        checkpoint = {"game": "demo", "stage": "entry", "id": "1", "tools": TOOLS,
                      "goal": "Open the door", "targets": {"door": [1, 1]}}
        evidence = {"frame": Image.new("RGB", (2, 2)), "history": [{"id": "1", "text": "Found the key"}]}
        with patch("evaluation.judge.request_teacher_verification", return_value={"action": CLICK}) as request:
            self.assertEqual(providers.verify_teacher_action(evidence, "Open it", CLICK, checkpoint), CLICK)
        inputs = request.call_args.args[1]["inputs"]
        self.assertEqual(inputs["evidence"]["history"], evidence["history"])
        self.assertNotIn("targets", inputs["checkpoint"])
        with patch("evaluation.judge.request_teacher_verification", return_value={"name": "mouse_click", "arguments": {}}):
            with self.assertRaisesRegex(ValueError, "required property"):
                providers.verify_teacher_action(evidence, "Open it", CLICK, checkpoint)

    def test_scoring_includes_optional_arguments_used_by_the_reference(self):
        candidate = {"name": "keyboard_input", "arguments": {"target": "box", "text": "key"}}
        reference = {"name": "keyboard_input", "arguments": {**candidate["arguments"], "submit": True}}
        result = {"compatible": True, "correct": False, "parameter_scores": {"target": 1, "text": 1}}
        with patch("evaluation.judge.request_action_scores", return_value=result) as request:
            with self.assertRaisesRegex(ValueError, "Missing scores.*submit"):
                providers.action_evaluator({"messages": [], "tools": TOOLS}, candidate, reference)
        self.assertEqual(request.call_args.args[1]["inputs"]["required_parameters"], ["target", "text", "submit"])

    def test_goal_and_achievement_ids_are_checked(self):
        checkpoint = {"goal": "Open the door", "objective_goals": {"door": "Door open"},
                      "achievement_goals": {"seal": "Collect the wax seal"}}
        result = {"objectives": {"door": True}, "achievements": {"seal": False},
                  "terminal": True, "stage": "exit", "public_state": "The door is open"}
        frame = Image.new("RGB", (2, 2))
        with patch("evaluation.desktop.request_objectives", return_value=result) as request:
            self.assertEqual(providers.objective_checker(checkpoint, frame), result)
        self.assertEqual(request.call_args.args[1]["inputs"]["achievement_goals"], checkpoint["achievement_goals"])
        with patch("evaluation.desktop.request_objectives", return_value={"objectives": {"door": True}}):
            with self.assertRaisesRegex(ValueError, "configured achievements"):
                providers.objective_checker(checkpoint, frame)

    def test_summary_runs_through_episode_memory_with_event_ids(self):
        checkpoint = {"game": "demo", "id": "1", "goal": "Open the door"}
        memory = EpisodeMemory(checkpoint, {"recent_steps": 1, "fold_steps": 1,
                                            "summarizer": "evaluation.memory:summarizer"})
        event = {"stage": "entry", "state": "Hall", "reasoning": "Try the key",
                 "action": CLICK, "feedback": "Key found", "next_state": "At the door"}
        for _ in range(2):
            memory.append(event, None)
        result = {"episodic": [{"event_ids": ["1"], "text": "The key was found."}]}
        with patch("evaluation.memory.request_summary", return_value=result) as request:
            _, _, summary = memory.context("At the door", "entry")
        self.assertEqual(summary["episodic"], result["episodic"])
        self.assertEqual(request.call_args.args[1]["inputs"]["events"][0]["id"], "1")

    def test_offline_comparison_passes_dataset_images_and_tool_parameters(self):
        candidate = {"name": "mouse_click", "arguments": {"target": "wooden door"}}
        used = []

        def transport(operation, prompt, payload):
            used.append(operation)
            self.assertEqual(prompt, "")
            inputs = payload["inputs"]
            identifier = inputs["messages"][0]["content"][0]["image_id"]
            self.assertEqual(pixel(payload, identifier), (255, 0, 0))
            if operation == "agent":
                return {"reasoning": "Click the door", "action": candidate}
            self.assertEqual(inputs["required_parameters"], ["target"])
            self.assertEqual(inputs["tools"], TOOLS)
            self.assertEqual((inputs["candidate"], inputs["reference"]), (candidate, CLICK))
            return {"compatible": True, "correct": True, "parameter_scores": {"target": 0.9}}

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            Image.new("RGB", (3, 3), "red").save(directory / "observation.png")
            source = directory / "test.jsonl"
            source.write_text(json.dumps({"images": ["observation.png"], "tools": TOOLS,
                                         "messages": [{"role": "user", "content": "<image>Open the door"},
                                                      {"role": "assistant", "tool_calls": [CLICK]}]}) + "\n",
                              encoding="utf-8")
            cfg = {"data": str(source), "action_evaluator": "evaluation.judge:action_evaluator"}
            with patch_live_requests(transport):
                report, _ = evaluate_offline(providers.agent_factory(cfg), cfg)
        self.assertEqual(used, ["agent", "action_evaluator"])
        self.assertEqual(report["overall"]["correct_action_percent"], 100)
        self.assertEqual(report["overall"]["exact_action_percent"], 0)

    def test_desktop_episode_connects_agent_grounding_objectives_and_judge(self):
        before = Image.new("RGB", (8, 8), "red")
        after = Image.new("RGB", (8, 8), "blue")
        used = []

        class Controller:
            def attach(self, title):
                return before

            def act(self, call, points, duration):
                now = time.perf_counter()
                return now, now, [(1.0, after)], "stable"

            def close(self):
                pass

        def transport(operation, prompt, payload):
            used.append(operation)
            data = payload["inputs"]
            if operation == "objective_checker":
                return {"objectives": {"stage_goal": pixel(payload, data["frame"]) == (0, 0, 255)}}
            if operation == "agent":
                self.assertEqual([msg["role"] for msg in data["messages"]], ["user"])
                self.assertEqual(data["model"], "closed-player")
                return {"reasoning": "Open the door", "action": CLICK}
            if operation == "grounder":
                self.assertEqual(pixel(payload, data["frame"]), (255, 0, 0))
                return {"target": [3, 4]}
            evidence = data["evidence"]
            self.assertEqual(evidence["frame"], evidence["frames"][-1])
            self.assertEqual(len(payload["images"]), 1)
            self.assertEqual(pixel(payload, evidence["frame"]), (255, 0, 0))
            return {"scores": dict.fromkeys(CRITERIA, 3), "evidence": dict.fromkeys(CRITERIA, "Door in image"),
                    "effective": True, "teacher_reliable": True}

        checkpoint = {"game": "demo", "id": "1", "stage": "entry", "goal": "Open the door", "budget": 5,
                      "tools": TOOLS, "window_title": "Desk"}
        environment = DesktopEnvironment({"grounder": "evaluation.desktop:grounder",
                                          "objective_checker": "evaluation.desktop:objective_checker"})
        with (patch("evaluation.desktop.DesktopController", return_value=Controller()),
              patch_live_requests(transport)):
            trace = run_checkpoint(providers.agent_factory({"model": "closed-player"}), environment, checkpoint,
                                   judge=providers.judge, require_judge_evidence=True)
            environment.close()
        self.assertEqual(used, ["objective_checker", "agent", "grounder", "objective_checker", "judge"])
        self.assertEqual(trace["stopped_at_step"], 1)
        self.assertTrue(trace["objectives"][0])
        self.assertEqual(trace["actions"][0]["quality"], 0.6)


if __name__ == "__main__":
    unittest.main()
