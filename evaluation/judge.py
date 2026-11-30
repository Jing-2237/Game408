"""Structured scoring for Game408 decisions and action candidates."""
from math import isfinite
from pathlib import Path

from evaluation.adapters import load_callable
from evaluation.providers import Request, checkpoint_info, checkpoint_request, object_response
from training.dataset import action

CRITERIA = {
    "action_selection": "Operation fits the subgoal and constraints, advances the task or tests a hypothesis.",
    "target_grounding": "Control matches the intent. Check click targets, drag endpoints, input fields and scroll panes.",
    "logical_validity": "The inference follows from known facts and justified assumptions.",
    "trajectory_consistency": "Reasoning matches the current branch, earlier outcomes and prerequisites.",
    "clue_use": "Relevant clues support the choice or rule out alternatives.",
    "memory_recall": "Earlier relevant facts are recalled accurately and used in the decision.",
    "action_judgment": "Prerequisites are identified and unverified effects are stated as expectations.",
}
RUBRIC = {
    "criteria": CRITERIA,
    "scale": {
        5: "Supported and complete", 4: "Minor error", 3: "Broadly sound with an important omission",
        2: "Partly supported with a major gap", 1: "Central judgment is wrong",
        0: "Contradicts evidence or omits essential information",
    },
    "evidence_scope": "pre_action",
    "unscored": None,
    "effective_action_types": ["necessary_navigation", "evidence_collection", "supported_test"],
}


def build_judge(spec):
    return load_callable(spec) if spec else None


def _sum_if_scored(scores, fields):
    values = [scores[key] for key in fields]
    return sum(values) if None not in values else None


def quality_from_scores(scores):
    values = [scores.get(name) for name in CRITERIA]
    return sum(values) / 35 if None not in values else None


def validate_judgment(result, *, require_evidence=False):
    scores = result["scores"]
    if set(scores) != set(CRITERIA):
        raise ValueError("Judge must return the seven named criteria")
    for key, value in scores.items():
        if value is not None and (type(value) is not int or not 0 <= value <= 5):
            raise ValueError(f"{key}: score must be null or an integer 0–5")
    quality = quality_from_scores(scores)
    if quality is None:
        quality = result.get("quality")
    if quality is not None and (type(quality) not in (int, float) or not isfinite(quality) or not 0 <= quality <= 1):
        raise ValueError("Judge quality must be in [0, 1]")
    effective = result.get("effective")
    if effective is not None and type(effective) is not bool:
        raise ValueError("Judge effective flag must be boolean")
    reliable = result.get("teacher_reliable")
    if reliable is not None and type(reliable) is not bool:
        raise ValueError("teacher_reliable must be boolean")
    evidence = result.get("evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("Judge evidence must be an object by criterion")
    if require_evidence:
        for name, score in scores.items():
            cited = evidence.get(name)
            if isinstance(cited, str):
                cited = cited.strip()
            if score is not None and (not isinstance(cited, (str, list, dict)) or not cited):
                raise ValueError(f"{name}: scored criterion requires supporting evidence")
    action_values = [scores[name] for name in list(CRITERIA)[:2]]
    reasoning_values = [scores[name] for name in list(CRITERIA)[2:]]
    return {"scores": scores, "quality": quality, "effective": effective,
            "training_scores": {
                "reasoning_support": _sum_if_scored(scores, ("logical_validity", "trajectory_consistency", "clue_use", "memory_recall")),
                "action_selection": scores["action_selection"],
                "execution_consistency": _sum_if_scored(scores, ("target_grounding", "action_judgment")),
            },
            "action": sum(action_values) / 10 if None not in action_values else None,
            "reasoning": sum(reasoning_values) / 25 if None not in reasoning_values else None,
            "excellent": quality > 0.93 if quality is not None else None,
            "evidence": evidence, "teacher_reliable": reliable}


def score_decision(evidence, action, rubric=None, *, judge, require_evidence=False):
    return validate_judgment(judge(evidence, action, rubric or RUBRIC), require_evidence=require_evidence)


def required_parameters(tools, reference):
    explicit = reference["arguments"]
    for entry in tools:
        function = entry["function"]
        if function["name"] == reference["name"]:
            mandatory = function.get("parameters", {}).get("required", [])
            return list(dict.fromkeys([*mandatory, *explicit]))
    return list(explicit)


def validate_action_verdict(verdict, reference, *, required=()):
    if not isinstance(verdict, dict):
        raise ValueError("Action verdict must be an object")
    compatibility = verdict.get("compatible")
    correct = verdict.get("correct")
    parameter_scores = verdict.get("parameter_scores")
    if not isinstance(parameter_scores, dict):
        raise ValueError("parameter_scores must map parameter names to scores")
    scores = list(parameter_scores.values())
    if type(compatibility) is not bool or type(correct) is not bool or (correct and not compatibility):
        raise ValueError("Invalid action verdict")
    missing = set(required or reference["arguments"]).difference(parameter_scores)
    if compatibility and missing:
        raise ValueError(f"Missing scores for reference parameters: {', '.join(sorted(missing))}")
    if compatibility and reference["arguments"] and not scores:
        raise ValueError("Compatible calls with required arguments need key-parameter scores")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in scores):
        raise ValueError("Parameter scores must lie in [0, 1]")
    return {"compatible": compatibility, "correct": correct, "parameter_scores": parameter_scores}


def action_match(candidate, reference, context, evaluator=None, *, required=()):
    if candidate is None:
        return 0.0, False
    if candidate == reference:
        return 1.0, True
    if evaluator is None:
        same_operation = candidate["name"] == reference["name"]
        signature = reference["arguments"]
        scores = [float(candidate["arguments"].get(k) == v) for k, v in signature.items()]
        correct = same_operation and candidate["arguments"] == signature
        return float(same_operation) * min(scores, default=1.0), correct
    verdict = validate_action_verdict(evaluator(context, candidate, reference), reference, required=required)
    if not verdict["compatible"]:
        return 0.0, False
    scores = verdict["parameter_scores"]
    keys = required if required else reference["arguments"]
    reward = min((scores[key] for key in keys), default=1.0)
    return reward, verdict["correct"]


JUDGE_PROMPT = ""


def request_judgment(prompt, payload):
    raise NotImplementedError("Configure the decision judging API")


def judge(evidence, decision, rubric):
    request = Request()
    payload = request.payload({"evidence": request.evidence(evidence), "decision": decision, "rubric": rubric})
    result = object_response("judge", request_judgment, JUDGE_PROMPT, payload)
    if not isinstance(result.get("scores"), dict):
        raise ValueError("judge response requires scores")
    return validate_judgment(result, require_evidence=True)


TEACHER_VERIFICATION_PROMPT = ""


def request_teacher_verification(prompt, payload):
    raise NotImplementedError("Configure the teacher action verification API")


def verify_teacher_action(evidence, reasoning, proposed_action, checkpoint):
    from evaluation.rollout import validate_call

    request = checkpoint_request(checkpoint)
    tools = checkpoint.get("tools", [])
    payload = request.payload({"evidence": request.evidence(evidence), "reasoning": reasoning,
                               "proposed_action": proposed_action, "tools": tools,
                               "checkpoint": checkpoint_info(checkpoint)})
    result = object_response("verify_teacher_action", request_teacher_verification, TEACHER_VERIFICATION_PROMPT, payload)
    return validate_call(action(result.get("action", result)), tools)


ACTION_SCORE_PROMPT = ""


def request_action_scores(prompt, payload):
    raise NotImplementedError("Configure the action scoring API")


def action_evaluator(context, candidate, reference):
    if isinstance(context, list):
        context = {"messages": context}
    request = Request(context.get("resolve", Path))
    tools = context.get("tools", [])
    required = required_parameters(tools, reference)
    inputs = {"messages": request.messages(context.get("messages", [])), "tools": tools,
              "candidate": candidate, "reference": reference, "required_parameters": required}
    if context.get("evidence") is not None:
        inputs["evidence"] = request.evidence(context["evidence"])
    result = object_response("action_evaluator", request_action_scores, ACTION_SCORE_PROMPT, request.payload(inputs))
    return validate_action_verdict(result, reference, required=required)
