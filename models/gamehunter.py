"""Qwen3.5 multimodal generation and completion scoring with optional LoRA."""
import json
import re
from pathlib import Path
from typing import NamedTuple

from training.dataset import action


class ContextBudgetError(ValueError):
    pass


def read_context_image(value, resolve):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    with Image.open(resolve(value)) as image:
        return image.convert("RGB")


def snapshot_live_context(context, resolve):
    """Materialize the frames for a teacher that will score the decision later."""
    snapshot = []
    for message in context:
        content = message["content"]
        if isinstance(content, list):
            blocks = []
            for block in content:
                if block["type"] == "image":
                    image = read_context_image(block["image"], resolve)
                    block = block | {"image": image.copy()}
                blocks.append(block)
            message = message | {"content": blocks}
        snapshot.append(message)
    return snapshot


def fit_live_prefix(agent, context, tools, resolve, reserve_tokens):
    """Preserve task text, current view and recalled evidence within the token budget."""
    images = [block for msg in context if isinstance(msg["content"], list)
              for block in msg["content"] if block["type"] == "image"]
    feedback = sum(bool(block.get("feedback_frame")) for block in images)
    variants = [(feedback, None)]
    if feedback > 2:
        variants.append((2, None))
    if feedback:
        variants.append((0, None))
    if images:
        variants.extend((0, side) for side in (768, 512, 384))
    for keep, side in variants:
        candidate = context
        if keep != feedback or side is not None:
            candidate = []
            remaining = feedback
            for msg in context:
                blocks = msg["content"]
                if not isinstance(blocks, list):
                    candidate.append(msg)
                    continue
                retained = []
                for block in blocks:
                    if block.get("feedback_frame"):
                        if block["type"] == "image":
                            remaining -= 1
                            if remaining >= keep:
                                continue
                        elif not keep:
                            continue
                    if block["type"] == "image" and side is not None:
                        block = block | {"max_side": min(side, block.get("max_side") or side)}
                    retained.append(block)
                candidate.append(msg | {"content": retained})
        try:
            prefix = agent.prefix(candidate, tools, resolve, reserve_tokens=reserve_tokens)
        except ContextBudgetError as error:
            budget_error = error
        else:
            return prefix, candidate
    raise budget_error


def strip_json_fence(text):
    text = text.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ("```json", "```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def parse_output(text, tools=()):
    cleaned = strip_json_fence(text.split("<|im_end|>", 1)[0])
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", cleaned, re.S)
    if match:
        if cleaned[match.end():].strip() or '<tool_call>' in cleaned[:match.start()] or '<tool_call>' in match[1]:
            raise ValueError('Expected one complete tool call at the end of the response')
        body = match[1]
        function = re.fullmatch(r"<function=([^>]+)>\s*(.*?)\s*</function>", body, re.S)
        if not function:
            return cleaned[:match.start()].strip(), action(body)
        schemas = {
            entry["function"]["name"]: entry["function"].get("parameters", {}).get("properties", {})
            for entry in tools if "function" in entry
        }
        properties = schemas.get(function[1], {})
        pattern = r"<parameter=([^>]+)>\s?\n?(.*?)\n?</parameter>"
        arguments = {}
        for parameter in re.finditer(pattern, function[2], re.S):
            key, value = parameter.groups()
            if key in arguments:
                raise ValueError("Duplicate tool parameter")
            prop = properties.get(key, {})
            if prop.get("type") not in (None, "string") or key in ("submit", "top_k", "filters", "duration_seconds"):
                value = {"True": "true", "False": "false", "None": "null"}.get(value, value)
                value = json.loads(value)
            arguments[key] = value
        if re.sub(pattern, "", function[2], flags=re.S).strip():
            raise ValueError("Malformed native tool parameters")
        return cleaned[:match.start()].strip(), action({"name": function[1], "arguments": arguments})
    value = json.loads(cleaned)
    if isinstance(value, dict) and "action" in value:
        reasoning = value.get("reasoning", "")
        if reasoning is None:
            reasoning = ""
        elif not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, ensure_ascii=False)
        return reasoning, action(value["action"])
    return "", action(value)


class InferenceAssets(NamedTuple):
    base: str
    revision: str | None
    adapter: str | None
    adapter_revision: str | None
    processor: str
    processor_revision: str | None
    shareable: bool


def resolve_inference_assets(cfg):
    from peft import PeftConfig
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    model_id = cfg["model"]
    revision = cfg.get("model_revision")
    adapter = cfg.get("adapter")
    adapter_revision = cfg.get("adapter_revision")
    base = model_id
    exported_processor = None
    shareable = False
    local_only = cfg.get("local_files_only", False)
    path = Path(model_id).expanduser()
    if adapter is None:
        if path.exists():
            adapter = model_id if (path / "adapter_config.json").is_file() else None
        else:
            if path.is_absolute() or model_id.startswith("."):
                raise FileNotFoundError(path)
            try:
                hf_hub_download(model_id, "adapter_config.json", revision=revision,
                                local_files_only=local_only)
                adapter = model_id
                adapter_revision = revision
            except LocalEntryNotFoundError:
                if not local_only:
                    raise
            except EntryNotFoundError:
                pass
    if adapter:
        peft_cfg = PeftConfig.from_pretrained(adapter, revision=adapter_revision,
                                              local_files_only=local_only)
        shareable = (peft_cfg.peft_type == "LORA" and peft_cfg.bias == "none"
                     and not peft_cfg.modules_to_save and not getattr(peft_cfg, "trainable_token_indices", None))
        if adapter == model_id:
            base = cfg.get("base_model") or peft_cfg.base_model_name_or_path
            revision = cfg.get("base_revision") or peft_cfg.revision
        elif revision is None and model_id == peft_cfg.base_model_name_or_path:
            revision = peft_cfg.revision
    if adapter and not cfg.get("processor"):
        adapter_path = Path(adapter).expanduser()
        if adapter_path.is_dir():
            if (adapter_path / "processor_config.json").is_file():
                exported_processor = adapter
        else:
            try:
                hf_hub_download(adapter, "processor_config.json", revision=adapter_revision,
                                local_files_only=local_only)
                exported_processor = adapter
            except (EntryNotFoundError, LocalEntryNotFoundError):
                pass
    processor = cfg.get("processor") or exported_processor or base
    processor_revision = (cfg.get("processor_revision") if cfg.get("processor") else
                          adapter_revision if exported_processor else revision)
    local_base = Path(base).expanduser()
    if local_base.is_dir():
        base = str(local_base.resolve())
    return InferenceAssets(base, revision, adapter, adapter_revision, processor, processor_revision, shareable)


def load_agent(config, **options):
    return QwenAgent(config if isinstance(config, dict) else {"model": config}, **options)


class QwenAgent:
    @classmethod
    def for_processor(cls, processor, cfg):
        import torch

        formatter = cls.__new__(cls)
        formatter.torch = torch
        formatter.processor = processor
        formatter.tokenizer = processor.tokenizer
        formatter.max_context = int(cfg.get("max_context", 16384))
        formatter.max_new_tokens = int(cfg.get("max_new_tokens", 512))
        formatter.device = torch.device("cpu")
        return formatter

    def __init__(self, cfg, *, assets=None, shared_model=None, adapter_name="default"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from peft import PeftModel

        assets = assets or resolve_inference_assets(cfg)
        local_only = cfg.get("local_files_only", False)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(assets.processor, revision=assets.processor_revision,
                                                       local_files_only=local_only)
        self.tokenizer = self.processor.tokenizer
        device = cfg.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        dtype = cfg.get("dtype") or ("bfloat16" if device.startswith("cuda") else "float32")
        self.max_context = int(cfg.get("max_context", 16384))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 512))
        if shared_model is not None:
            self.model = shared_model
            self.model.load_adapter(assets.adapter, adapter_name, revision=assets.adapter_revision,
                                    is_trainable=False, torch_device=str(self.device), local_files_only=local_only)
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                assets.base, revision=assets.revision, dtype=getattr(torch, dtype), device_map={"": device},
                local_files_only=local_only
            )
            if assets.adapter:
                self.model = PeftModel.from_pretrained(
                    self.model, assets.adapter, adapter_name=adapter_name, revision=assets.adapter_revision,
                    is_trainable=False, local_files_only=local_only
                )
        self.model.eval()

    def prefix(self, context, tools, resolve, *, reserve_tokens=1):
        messages = []
        for original in context:
            msg = original.copy()
            if isinstance(msg["content"], list):
                blocks = []
                for original_block in msg["content"]:
                    block = original_block.copy()
                    block.pop("feedback_frame", None)
                    max_side = block.pop("max_side", None)
                    if block.get("type") == "image":
                        value = read_context_image(block["image"], resolve)
                        if max_side and max(value.size) > max_side:
                            value = value.copy()
                            value.thumbnail((max_side, max_side))
                        block["image"] = value
                    blocks.append(block)
                msg["content"] = blocks
            messages.append(msg)
        encoded = self.processor.apply_chat_template(
            messages, tools=tools or None, enable_thinking=False, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt"
        )
        prompt_tokens = encoded["input_ids"].shape[-1]
        if prompt_tokens + reserve_tokens > self.max_context:
            raise ContextBudgetError(f"Prompt needs {prompt_tokens} tokens plus {reserve_tokens} "
                                     f"response tokens with max_context={self.max_context}")
        return encoded.to(self.device)

    def target_tokens(self, context, tools, target, weights=(1.0, 1.0)):
        opts = dict(tools=tools or None, enable_thinking=False, tokenize=False)
        prompt = self.processor.apply_chat_template(context, add_generation_prompt=True, **opts)
        full = self.processor.apply_chat_template([*context, target], add_generation_prompt=False, **opts)
        if not full.startswith(prompt):
            raise ValueError("This chat template does not support Qwen-style assistant continuations")
        text = full[len(prompt):].removesuffix("\n")
        if not text:
            raise ValueError("Empty assistant continuation")
        boundary = text.find("<tool_call>")
        split = boundary if boundary >= 0 else len(text)
        tokens = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = self.torch.tensor(tokens.input_ids, device=self.device)
        scores = self.torch.tensor([weights[int(end > split)] for _, end in tokens.offset_mapping],
                                   device=self.device, dtype=self.torch.float32)
        return ids, scores

    def generate(self, prefix, *, temperature=0.0, count=1, max_new_tokens=None):
        max_new = min(max_new_tokens or self.max_new_tokens,
                      self.max_context - prefix["input_ids"].shape[-1])
        kwargs = dict(do_sample=temperature > 0, max_new_tokens=max_new,
                      repetition_penalty=1.0, use_cache=True)
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=1.0, top_k=0)
        for _ in range(count):
            with self.torch.no_grad():
                ids = self.model.generate(**prefix, **kwargs)
            yield ids[0, prefix["input_ids"].shape[-1]:].detach()

    def decode(self, ids):
        return self.tokenizer.decode(ids.tolist(), skip_special_tokens=False)

    def logits(self, prefix, ids):
        from training.verl_backend import completion_logits

        ids = ids.to(self.device).flatten()
        if prefix["input_ids"].shape[-1] + ids.numel() > self.max_context:
            raise ValueError(f"Prompt and completion exceed max_context={self.max_context}")
        return completion_logits(self.model, prefix, ids)


CLOSED_AGENT_PROMPT = ""


def request_agent_action(prompt, payload):
    raise NotImplementedError("Configure the closed player API")


class ClosedAgent:
    def __init__(self, cfg):
        self.model = cfg.get("model")
        self.max_new_tokens = cfg.get("max_new_tokens", 512)

    def prefix(self, context, tools, resolve):
        from evaluation.providers import Request
        from evaluation.rollout import SYSTEM_PROMPT

        request = Request(resolve)
        messages = [message for message in context
                    if message["role"] != "system" or message["content"] != SYSTEM_PROMPT]
        inputs = {"messages": request.messages(messages), "tools": tools, "max_new_tokens": self.max_new_tokens}
        if self.model:
            inputs["model"] = self.model
        return request.payload(inputs)

    def generate(self, prefix):
        from evaluation.providers import response

        raw = response("agent", request_agent_action, CLOSED_AGENT_PROMPT, prefix)
        if isinstance(raw, dict):
            raw = json.dumps(raw, ensure_ascii=False)
        if not isinstance(raw, str):
            raise ValueError("agent response must be text or a JSON object")
        yield raw

    def decode(self, result):
        return result


def agent_factory(cfg):
    return ClosedAgent(cfg)
