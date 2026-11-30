"""Aggregate objective completion, action metrics, and decision scores."""
from collections import defaultdict
from math import isfinite
from statistics import fmean

from evaluation.adapters import outcome_map
from evaluation.judge import CRITERIA, quality_from_scores


def decision_percentages(actions):
    columns = defaultdict(list)
    for action in actions:
        verdict = action.get("judge") or {}
        scores = verdict.get("scores") or action.get("scores") or {}
        for name, value in scores.items():
            if value is not None:
                columns[name].append(value)
    if not columns:
        return {}
    scores = {name: 20 * fmean(columns[name]) if columns[name] else None for name in CRITERIA}
    action_names = list(CRITERIA)[:2]
    reasoning_names = list(CRITERIA)[2:]

    def mean(names):
        return fmean(scores[n] for n in names) if all(scores[n] is not None for n in names) else None

    return {"criteria_percent": scores, "criteria_counts": {n: len(columns[n]) for n in CRITERIA},
            "action_percent": mean(action_names), "reasoning_percent": mean(reasoning_names)}


def summarize_runs(traces):
    objectives_by_game = defaultdict(list)
    achievements_by_game = defaultdict(dict)
    all_actions = []
    for trace in traces:
        objectives = trace["objectives"]
        if not objectives or any(type(completed) is not bool for completed in objectives):
            raise ValueError("Each run must contain boolean objective results.")
        game = trace["game"]
        objectives_by_game[game].extend(objectives)
        achievements = outcome_map(trace.get("achievements", {}), allow_empty=True)
        combined = achievements_by_game[game]
        for name, completed in achievements.items():
            combined[name] = combined.get(name, False) or completed
        all_actions.extend(trace["actions"])
    effective = [action["effective"] for action in all_actions]
    latencies = [action["latency_seconds"] for action in all_actions if action["latency_seconds"] is not None]
    if any(x is not None and type(x) is not bool for x in effective) or any(
        type(number) not in (int, float) or not isfinite(number) or number < 0 for number in latencies
    ):
        raise ValueError("Actions require boolean/null effectiveness and finite, nonnegative or null latency")
    qualities = []
    for action in all_actions:
        verdict = action.get("judge") or {}
        quality = action.get("quality")
        if quality is None:
            quality = verdict.get("quality")
        if quality is None:
            quality = quality_from_scores(verdict.get("scores") or action.get("scores") or {})
        if quality is None:
            continue
        if type(quality) not in (int, float) or not isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError("Recorded step quality must be in [0, 1]")
        qualities.append(quality)
    game_rates = [fmean([*objectives, *achievements_by_game[game].values()])
                  for game, objectives in objectives_by_game.items()]
    result = {
        "games": len(game_rates), "actions": len(all_actions),
        "score_percent": 100 * fmean(game_rates) if game_rates else None,
        "efficiency_percent": 100 * sum(effective) / len(effective) if effective and None not in effective else None,
        "mean_latency_seconds": fmean(latencies) if latencies else None,
        "mean_step_quality": fmean(qualities) if qualities else None,
        "scored_steps": len(qualities),
    }
    if len(latencies) != len(all_actions):
        result["actions_with_latency"] = len(latencies)
    if any("step_interval_seconds" in action for action in all_actions):
        intervals = [action["step_interval_seconds"] for action in all_actions
                     if action.get("step_interval_seconds") is not None]
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in intervals):
            raise ValueError("Step intervals must be finite and nonnegative")
        result["mean_step_interval_seconds"] = fmean(intervals) if intervals else None
    if None in effective:
        result["actions_with_effectiveness"] = sum(x is not None for x in effective)
    result.update(decision_percentages(all_actions))
    return result
