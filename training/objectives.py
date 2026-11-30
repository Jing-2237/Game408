"""GameHunter token objectives for the verl FSDP worker."""
import math

from evaluation.judge import action_match, required_parameters
from evaluation.rollout import validate_call
from models.gamehunter import fit_live_prefix, parse_output
from training.verl_backend import append_text_tokens, sequence_logprobs


def job(kind, prefix, tokens, weight, **payload):
    return {"kind": kind, "prefix": dict(prefix), "tokens": tokens.cpu(), "weight": weight, **payload}


def supervised_job(agent, item, resolve, weight, *, omit_reasoning=False):
    context, target, weights = item.context, item.target, item.weights
    if omit_reasoning:
        context = [msg | {"content": ""} if msg["role"] == "assistant" else msg
                   for msg in context if msg["role"] != "assistant" or msg.get("tool_calls")]
        target = target | {"content": ""}
        weights = (0.0, weights[1])
    prefix = agent.prefix(context, item.tools, resolve)
    ids, mask = agent.target_tokens(context, item.tools, target, weights)
    return job("sft", prefix, ids, weight, mask=mask)


def truncate_advantages(value, correctness):
    if len(value) != 4 or len(correctness) != 4:
        raise ValueError("Expected four student candidate advantages")
    return [x if correct else min(x, 0.0) for x, correct in zip(value, correctness)]


def advantages(rewards, correctness, delta):
    import torch
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    if len(rewards) != 5:
        raise ValueError("GRPO expects four student candidates and one final teacher candidate")
    values = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)
    normalized, _ = compute_grpo_outcome_advantage(
        values, torch.ones_like(values), [0] * len(rewards), epsilon=delta
    )
    return truncate_advantages(normalized[:4, 0].tolist(), correctness)


def prepare_group(agent, context, tools, reasoning, reference, resolve, cfg, evaluator, *, evidence=None):
    if not reasoning.strip():
        raise ValueError("A teacher rationale is required to fix the action intent")
    context = [*context, {"role": "user", "content":
        f"Fixed action intent and its reasoning:\n{reasoning}\nReturn only one native tool call."}]
    temperature = float(cfg["temperature"])
    reference = validate_call(reference, tools)
    target = {"role": "assistant", "content": "",
              "tool_calls": [{"type": "function", "function": reference}]}
    ref_ids, _ = agent.target_tokens(context, tools, target)
    delimiter_ids = [agent.tokenizer.encode(tag, add_special_tokens=False)
                     for tag in ("<tool_call>", "</tool_call>")]
    if any(len(ids) != 1 for ids in delimiter_ids):
        raise ValueError("GRPO expects a tokenizer with dedicated native tool-call delimiters")
    start_token, end_token = (ids[0] for ids in delimiter_ids)
    ref_tokens = ref_ids.tolist()
    start = ref_tokens.index(start_token)
    end = ref_tokens.index(end_token, start + 1)
    ref_ids = ref_ids[:end + 1]
    budget = max(ref_ids.numel(), start + 1 + (cfg.get("max_new_tokens") or 512))
    prefix, context = fit_live_prefix(agent, context, tools, resolve, budget)
    action_prefix = append_text_tokens(prefix, ref_ids[:start + 1])
    candidates = list(agent.generate(action_prefix, temperature=temperature, count=4, stop_token=end_token))
    rewards, correct = [], []
    required = required_parameters(tools, reference)
    evaluation_context = {"messages": context, "tools": tools, "resolve": resolve}
    if evidence is not None:
        evaluation_context["evidence"] = evidence
    for ids in candidates:
        try:
            _, proposal = parse_output("<tool_call>" + agent.decode(ids), tools)
            proposal = validate_call(proposal, tools)
        except (KeyError, TypeError, ValueError):
            proposal = None
        reward, valid = action_match(proposal, reference, evaluation_context,
                                     evaluator, required=required)
        rewards.append(reward)
        correct.append(valid)
    adv = advantages([*rewards, 1.0], correct, cfg["advantage_epsilon"])
    old = [agent.old_logprobs(action_prefix, ids, temperature) if advantage else None
           for ids, advantage in zip(candidates, adv)]
    return prefix, action_prefix, candidates, old, adv, ref_ids, temperature


def grpo_jobs(group, cfg, weight):
    prefix, action_prefix, candidates, old, adv, ref_ids, temperature = group
    jobs = [
        job("grpo", action_prefix, ids, weight / len(candidates), old=previous, advantage=advantage,
            temperature=temperature, clip=cfg["clip"])
        for ids, previous, advantage in zip(candidates, old, adv)
        if previous is not None
    ]
    jobs.append(job("teacher_ce", prefix, ref_ids, weight * cfg["teacher_ce_weight"]))
    return jobs


def should_intervene(scores, size=16, threshold=0.32):
    return bool(scores) and math.prod(scores[-size:]) < threshold


def log_topk_buckets(logits, index, duplicate_last=None):
    """Return log masses of individual top-k tokens and of their complement."""
    import torch

    values = logits.float()
    if values.size(-1) <= index.size(-1):
        raise ValueError("Top-k grouping requires at least one vocabulary token in the tail")
    log_total = torch.logsumexp(values, dim=-1, keepdim=True)
    selected = values.gather(-1, index) - log_total
    if duplicate_last is not None:
        extra = selected[:, -1:].masked_fill(duplicate_last[:, None], -torch.inf)
        selected = torch.cat((selected[:, :-1], extra), dim=-1)
    tail = torch.logsumexp(values.scatter(-1, index, -torch.inf), dim=-1, keepdim=True) - log_total
    return torch.cat((selected, tail), dim=-1)


def log_group_buckets(logits, group_ids, group_count):
    import torch

    values = logits.float()
    group_ids = group_ids.expand_as(values)
    shape = (values.size(0), group_count)
    max_by_group = values.new_full(shape, -torch.inf)
    max_by_group.scatter_reduce_(1, group_ids, values.detach(), reduce="amax")
    offsets = max_by_group.gather(1, group_ids)
    offsets = offsets.masked_fill(~offsets.isfinite(), 0)
    totals = values.new_zeros(shape)
    totals.scatter_add_(1, group_ids, (values - offsets).exp())
    log_totals = totals.masked_fill(totals == 0, 1).log()
    return max_by_group + log_totals - torch.logsumexp(values, dim=-1, keepdim=True)


def distill_job(student, teacher, student_prefix, teacher_context, tools, ids, resolve,
                 cfg, grouping, weight):
    if student.tokenizer.get_vocab() != teacher.tokenizer.get_vocab():
        raise ValueError("OPD requires identical student and teacher token-to-ID mappings")
    teacher_prefix, _ = fit_live_prefix(teacher, teacher_context, tools, resolve, ids.numel())
    teacher_prompt_tokens = teacher_prefix["input_ids"].shape[-1]
    with teacher.torch.no_grad():
        logits = teacher.logits(teacher_prefix, ids)
        if logits.ndim != 2 or logits.size(0) != ids.numel():
            raise ValueError("OPD requires one teacher prediction per sampled student token")
        if grouping is None:
            top_k = int(cfg["opd_top_k"])
            include_sampled = cfg.get("opd_grouping") == "topk_sampled_tail"
            if not 1 <= top_k or top_k + include_sampled >= logits.size(-1):
                raise ValueError("OPD top-k must leave at least one vocabulary token in the tail")
            index = logits.topk(top_k, dim=-1).indices
            duplicate_last = None
            if include_sampled:
                sampled = ids.to(logits.device)[:, None]
                duplicate_last = (index == sampled).any(-1)
                index = teacher.torch.cat((index, sampled), dim=-1)
            target = log_topk_buckets(logits, index, duplicate_last)
            return job("opd_topk_tail", student_prefix, ids, weight, group_ids=index.cpu(),
                       teacher_log_probs=target.cpu(), vocab_size=logits.size(-1),
                       teacher_prompt_tokens=teacher_prompt_tokens, teacher_head_size=top_k,
                       duplicate_last=None if duplicate_last is None else duplicate_last.cpu())
        groups = teacher.torch.as_tensor(grouping(logits), device=logits.device)
        if groups.is_floating_point() or groups.is_complex() or groups.dtype == teacher.torch.bool:
            raise ValueError("OPD group IDs must be integers")
        groups = groups.long()
        if groups.ndim not in (1, 2) or groups.size(-1) != logits.size(-1):
            raise ValueError("OPD group IDs must have shape [vocab] or [completion_tokens, vocab]")
        if groups.ndim == 2 and groups.size(0) != logits.size(0):
            raise ValueError("OPD requires one grouping per completion token")
        count = int(groups.max().item()) + 1
        if groups.min().item() < 0 or count > logits.size(-1):
            raise ValueError("OPD group IDs must be nonnegative and fit the vocabulary")
        target = log_group_buckets(logits, groups, count)
        return job("opd_groups", student_prefix, ids, weight, group_ids=groups.cpu(),
                   teacher_log_probs=target.cpu(), vocab_size=logits.size(-1),
                   teacher_prompt_tokens=teacher_prompt_tokens)


def opd_batch_metrics(jobs):
    import torch

    metrics = {
        "opd_decisions": len(jobs),
        "opd_max_student_prompt_tokens": max(item["prefix"]["input_ids"].shape[-1] for item in jobs),
        "opd_max_teacher_prompt_tokens": max(item["teacher_prompt_tokens"] for item in jobs),
        "opd_max_response_tokens": max(item["tokens"].numel() for item in jobs),
    }
    if jobs[0]["kind"] == "opd_topk_tail":
        head_size = jobs[0]["teacher_head_size"]
        log_probs = torch.cat([item["teacher_log_probs"] for item in jobs])
        head_mass = log_probs[:, :head_size].exp().cumsum(-1)
        for size in sorted({32, 64, head_size}):
            if size <= head_size:
                metrics[f"opd_teacher_mass_at_{size}"] = head_mass[:, size - 1].mean().item()
        metrics["opd_teacher_tail_mass_p95"] = log_probs[:, -1].exp().quantile(0.95).item()
        if jobs[0]["duplicate_last"] is not None:
            counted = torch.cat([item["duplicate_last"] for item in jobs])
            metrics["opd_sampled_outside_teacher_topk_fraction"] = (~counted).float().mean().item()
    return metrics


def job_loss(logits, tokens, spec):
    import torch

    kind = spec["kind"]
    if kind == "sft":
        mask = spec["mask"].to(logits.device)
        return -(sequence_logprobs(logits, tokens) * mask).sum() / mask.gt(0).sum().clamp_min(1)
    if kind == "teacher_ce":
        return -sequence_logprobs(logits, tokens).sum()
    if kind == "grpo":
        advantage, clip = spec["advantage"], spec["clip"]
        if not advantage:
            return logits[0, 0].float() * 0
        current = sequence_logprobs(logits, tokens, spec["temperature"])
        previous = spec["old"].to(logits.device)
        log_ratio = current - previous
        selected = (log_ratio.clamp_max(math.log1p(clip)) if advantage > 0
                    else log_ratio.clamp_min(math.log1p(-clip)))
        return -advantage * selected.exp().mean()
    if logits.size(-1) != spec["vocab_size"]:
        raise ValueError("Teacher and student vocabulary dimensions differ")
    teacher = spec["teacher_log_probs"].to(logits.device)
    if logits.size(0) != teacher.size(0) or logits.size(0) != tokens.numel():
        raise ValueError("OPD requires one student and teacher prediction per sampled token")
    groups = spec["group_ids"].to(logits.device)
    if kind == "opd_topk_tail":
        duplicate_last = spec.get("duplicate_last")
        if duplicate_last is not None:
            duplicate_last = duplicate_last.to(logits.device)
        student = log_topk_buckets(logits, groups, duplicate_last)
    elif kind == "opd_groups":
        student = log_group_buckets(logits, groups, teacher.size(-1))
    else:
        raise ValueError(f"Unknown token objective {kind}")
    empty = teacher == -torch.inf
    log_ratio = teacher.masked_fill(empty, 0) - student.masked_fill(empty, 0)
    teacher_mass = teacher.exp()
    near = (~empty) & (log_ratio.abs() < 0.01)
    delta = log_ratio.masked_fill(~near, 0)
    # Evaluate p * (log(p/q) - 1) + q without cancellation near p == q.
    near_loss = teacher_mass * delta.square() * (0.5 - delta / 6 + delta.square() / 24)
    loss = teacher_mass * log_ratio - teacher_mass + student.exp()
    return torch.where(near, near_loss, loss).sum(-1).mean()
