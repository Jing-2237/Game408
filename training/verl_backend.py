"""verl FSDP engine for multimodal GameHunter training and live rollouts."""
import re
from copy import deepcopy
from datetime import timedelta
from pathlib import Path


def to_device(values, device):
    return {key: value.to(device) for key, value in values.items()}


def append_text_tokens(prefix, tokens):
    import torch

    inputs = dict(prefix)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], tokens[None]), dim=-1)
    for name, pad_value in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if name in inputs:
            field = inputs[name]
            inputs[name] = torch.cat((field, field.new_full((1, tokens.numel()), pad_value)), dim=-1)
    return inputs


def completion_logits(model, prefix, completion):
    """Align the logit at each prefix boundary with the next completion token."""
    size = completion.numel()
    if not size:
        raise ValueError("Empty completion")
    inputs = append_text_tokens(prefix, completion[:-1])
    return model(**inputs, use_cache=False, logits_to_keep=size).logits[0]


def next_logits(model, prefix, generated, cache):
    """Prefill the vision tokens once, then advance the Qwen KV cache one token."""
    import torch

    native = getattr(model, "module", model)
    if hasattr(native, "get_base_model"):
        native = native.get_base_model()
    if cache is None:
        native.model.rope_deltas = None
        output = model(**prefix, use_cache=True, logits_to_keep=1)
    else:
        prompt = prefix["input_ids"]
        mask = prefix.get("attention_mask", torch.ones_like(prompt))
        mask = torch.cat((mask, mask.new_ones((1, len(generated)))), dim=-1)
        position = (mask.sum(dim=-1, keepdim=True) - 1).unsqueeze(0).expand(3, -1, -1)
        if native.model.rope_deltas is not None:
            position = position + native.model.rope_deltas
        output = model(input_ids=generated[-1].reshape(1, 1), attention_mask=mask,
                       position_ids=position, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return output.logits[0, -1].float(), output.past_key_values


def sequence_logprobs(logits, tokens, temperature=1):
    import torch

    scores = logits.float() / temperature
    return scores.gather(-1, tokens[:, None]).squeeze(-1) - torch.logsumexp(scores, dim=-1)


def split_jobs(jobs, n_ranks):
    """Normalize the global weighted objective under FSDP's rank-averaged gradients."""
    shards = [[dict(job, weight=job["weight"] * n_ranks) for job in jobs[rank::n_ranks]]
              for rank in range(n_ranks)]
    steps = max(map(len, shards))
    filler = dict(jobs[0], weight=0.0)
    return [shard + [filler] * (steps - len(shard)) for shard in shards]


def align_trainable_dtype(module):
    base_dtype = next(param.dtype for param in module.parameters()
                      if param.is_floating_point() and not param.requires_grad)
    for param in module.parameters():
        if param.requires_grad and param.is_floating_point() and param.dtype != base_dtype:
            param.data = param.data.to(base_dtype)
    return module


def gather_student_state(module):
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

    offload = next(module.parameters()).device.type != "cpu"
    options = FullStateDictConfig(offload_to_cpu=offload, rank0_only=True)
    with FSDP.state_dict_type(module, StateDictType.FULL_STATE_DICT, options):
        return module.state_dict()


def write_student_adapter(adapter, state, processor, target, base_id, revision):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path = Path(target)
    path.mkdir(parents=True, exist_ok=True)
    weights = {key: value.detach().cpu().contiguous().clone() for key, value in
               get_peft_model_state_dict(adapter, state_dict=state).items()}
    if not weights:
        raise ValueError("Student adapter state is empty")
    config = deepcopy(adapter.peft_config["default"])
    config.base_model_name_or_path = base_id
    config.revision = revision
    config.inference_mode = True
    processor.save_pretrained(path)
    save_file(weights, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    config.save_pretrained(path)


def build_engine(cfg, model_dir, adapter_dir, processor_dir, world_size):
    import torch
    from transformers import AutoModelForImageTextToText
    from verl.trainer.config.config import CheckpointConfig
    from verl.utils.fsdp_utils import get_init_weight_context_manager
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    class GameHunterFSDPEngine(FSDPEngineWithLMHead):
        def _build_module(self):
            # Qwen handles vision positions, completion logits and the hybrid KV cache.
            config = self.model_config
            init_weights = get_init_weight_context_manager(
                use_meta_tensor=not config.hf_config.tie_word_embeddings, mesh=self.device_mesh
            )
            with init_weights():
                model = AutoModelForImageTextToText.from_pretrained(
                    config.local_path, config=config.hf_config, dtype=torch.bfloat16
                )
            if config.enable_gradient_checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return model

        def _build_lora_module(self, module):
            return align_trainable_dtype(super()._build_lora_module(module))

        def forward_backward_batch(self, data, loss_function, forward_only=False):
            # Each TensorDict row identifies an independently sized multimodal job.
            losses = torch.zeros((), device=torch.cuda.current_device(), dtype=torch.float32)
            for index in range(len(data)):
                with self._gradient_sync_context(is_last_micro_batch=index + 1 == len(data)):
                    loss = loss_function(index)
                    loss.backward()
                    losses.add_(loss.detach())
            torch.distributed.all_reduce(losses, group=self.get_data_parallel_group())
            return {"metrics": {"loss": losses.item() / world_size}}

    targets = cfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj",
                                     "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                                     "out_proj"])
    model = HFModelConfig(
        path=model_dir, tokenizer_path=processor_dir, lora_adapter_path=adapter_dir,
        lora_rank=cfg.get("lora_rank", 64), lora_alpha=cfg.get("lora_alpha", 128),
        target_modules=targets, exclude_modules=cfg.get("lora_exclude_modules", r".*visual.*"),
        enable_gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        override_config={"attn_implementation": cfg.get("attention_backend", "sdpa")},
        use_remove_padding=False,
    )
    engine = GameHunterFSDPEngine(
        model_config=model,
        engine_config=FSDPEngineConfig(
            strategy="fsdp", fsdp_size=world_size, model_dtype="bf16", use_orig_params=True,
            wrap_policy={"transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"]},
            use_remove_padding=False, use_torch_compile=False,
            use_no_sync_for_gradient_accumulation=False,
        ),
        optimizer_config=FSDPOptimizerConfig(
            optimizer="AdamW", optimizer_impl="torch.optim",
            lr=cfg.get("learning_rate", 1e-5),
            weight_decay=cfg.get("weight_decay", 0.01),
            clip_grad=cfg.get("max_grad_norm", 1.0),
        ),
        checkpoint_config=CheckpointConfig(save_lora_only=True),
    )
    engine.initialize()
    for layer in engine.module.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    return engine


def resolve_model(cfg):
    """Resolve base weights, processor and any starting LoRA before FSDP initialization."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    from peft import PeftConfig

    supplied = cfg["model"]
    revision = cfg.get("model_revision")
    adapter_id = cfg.get("adapter")
    adapter_revision = cfg.get("adapter_revision")
    local_only = cfg.get("local_files_only", False)
    if not adapter_id:
        local = Path(supplied).expanduser()
        if local.exists():
            adapter_id = supplied if (local / "adapter_config.json").is_file() else None
        elif local.is_absolute() or supplied.startswith("."):
            raise FileNotFoundError(local)
        else:
            try:
                hf_hub_download(supplied, "adapter_config.json", revision=revision, local_files_only=local_only)
                adapter_id, adapter_revision = supplied, revision
            except LocalEntryNotFoundError:
                if not local_only:
                    raise
            except EntryNotFoundError:
                pass

    def local_snapshot(value, rev=None, patterns=None):
        path = Path(value).expanduser()
        if path.is_dir():
            return str(path.resolve())
        if path.is_absolute() or value.startswith("."):
            raise FileNotFoundError(path)
        return snapshot_download(value, revision=rev, allow_patterns=patterns, local_files_only=local_only)

    processor_patterns = ["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"]
    adapter_dir = None
    base_id = supplied
    if adapter_id:
        adapter_dir = local_snapshot(adapter_id, adapter_revision, [*processor_patterns, "adapter_model.*"])
        if not any((Path(adapter_dir) / name).is_file()
                   for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError(f"No adapter weights in {adapter_dir}")
        adapter_cfg = PeftConfig.from_pretrained(adapter_dir)
        if adapter_cfg.r != cfg.get("lora_rank", 64) or adapter_cfg.lora_alpha != cfg.get("lora_alpha", 128):
            raise ValueError("Adapter LoRA rank and alpha must match the training configuration")
        if adapter_id == supplied:
            base_id = cfg.get("base_model") or adapter_cfg.base_model_name_or_path
            revision = cfg.get("base_revision") or adapter_cfg.revision
    processor_id = cfg.get("processor")
    if not processor_id and adapter_dir and (Path(adapter_dir) / "processor_config.json").is_file():
        processor_id = adapter_dir
    base_dir = local_snapshot(base_id, revision, [*processor_patterns, "*.safetensors", "pytorch_model*.bin"])
    model_path = Path(base_dir)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"No model config.json in {base_dir}")
    if not any(model_path.glob("*.safetensors")) and not any(model_path.glob("pytorch_model*.bin")):
        raise FileNotFoundError(f"No model weights in {base_dir}")
    if Path(base_id).expanduser().is_dir():
        base_id = base_dir
    snapshot = Path(base_dir)
    if not Path(base_id).expanduser().is_dir() and snapshot.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", snapshot.name):
        revision = snapshot.name
    processor_dir = (local_snapshot(processor_id, cfg.get("processor_revision"), processor_patterns)
                     if processor_id else base_dir)
    return base_dir, adapter_dir, processor_dir, base_id, revision


class DistributedStudent:
    """Rank zero owns the game driver. All ranks participate in FSDP operations."""
    def __init__(self, cfg, rank, world_size):
        import torch
        from models.gamehunter import QwenAgent

        self.torch, self.dist = torch, torch.distributed
        self.rank, self.world_size, self.cfg = rank, world_size, cfg
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.control = self.dist.new_group(backend="gloo", timeout=timedelta(hours=10))
        model_paths = [None]
        if self.rank == 0:
            try:
                model_paths[0] = (resolve_model(cfg), None)
            except Exception as exc:
                model_paths[0] = (None, f"{type(exc).__name__}: {exc}")
        self.dist.broadcast_object_list(model_paths, src=0, group=self.control)
        paths, error = model_paths[0]
        if error:
            raise RuntimeError(error)
        base_dir, adapter_dir, processor_dir, self.base_id, self.revision = paths
        self.engine = build_engine(cfg, base_dir, adapter_dir, processor_dir, world_size)
        self.formatter = QwenAgent.for_processor(self.engine.model_config.get_processor(), cfg)
        self.tokenizer = self.formatter.tokenizer

    def prefix(self, context, tools, resolve, *, reserve_tokens=1):
        return self.formatter.prefix(context, tools, resolve, reserve_tokens=reserve_tokens)

    def target_tokens(self, context, tools, target, weights=(1.0, 1.0)):
        return self.formatter.target_tokens(context, tools, target, weights)

    def decode(self, tokens):
        return self.formatter.decode(tokens)

    def _call(self, operation, payload=None):
        # Scatter training rows by rank.
        remote = None if operation == "train" else payload
        self.dist.broadcast_object_list([(operation, remote)], src=0, group=self.control)
        return self._execute(operation, payload)

    def listen(self):
        while True:
            message = [None]
            self.dist.broadcast_object_list(message, src=0, group=self.control)
            operation, payload = message[0]
            if operation == "stop":
                return
            self._execute(operation, payload)

    def stop(self):
        self.dist.broadcast_object_list([("stop", None)], src=0, group=self.control)

    def generate(self, prefix, *, temperature=0, count=1, max_new_tokens=None, stop_token=None):
        budget = min(max_new_tokens or self.formatter.max_new_tokens,
                     self.formatter.max_context - prefix["input_ids"].shape[-1])
        if budget < 1:
            raise ValueError("The prompt leaves no room for a generated token")
        for _ in range(count):
            yield self._call("generate", (dict(prefix), float(temperature), budget, stop_token))

    def old_logprobs(self, prefix, tokens, temperature):
        return self._call("old_logprobs", (dict(prefix), tokens, float(temperature)))

    def update(self, jobs):
        for item in jobs:
            length = item["prefix"]["input_ids"].shape[-1] + item["tokens"].numel()
            if length > self.formatter.max_context:
                raise ValueError(f"Prompt and completion length {length} exceeds max_context")
        return self._call("train", split_jobs(jobs, self.world_size))

    def save(self, path, step, distributed=False):
        self._call("save", (str(path), step, distributed))

    def _execute(self, operation, payload):
        if operation == "train":
            local = [None]
            self.dist.scatter_object_list(local, payload, src=0, group=self.control)
            return self._train(local[0])
        if operation == "generate":
            return self._generate(*payload)
        if operation == "old_logprobs":
            prefix, tokens, temperature = payload
            with self.engine.eval_mode(), self.torch.no_grad():
                logits = completion_logits(self.engine.module, to_device(prefix, self.device),
                                           tokens.to(self.device))
                return sequence_logprobs(logits, tokens.to(self.device), temperature).cpu()
        if operation == "save":
            return self._save(*payload)
        raise ValueError(f"Unknown distributed operation: {operation}")

    def _generate(self, prefix, temperature, budget, stop_token=None):
        torch = self.torch
        prefix = to_device(prefix, self.device)
        generated = []
        cache = None
        generation = self.engine.model_config.generation_config
        eos = (generation.eos_token_id if generation is not None else None) or self.tokenizer.eos_token_id
        stop_tokens = set(eos if isinstance(eos, list) else [eos])
        if stop_token is not None:
            stop_tokens.add(stop_token)
        with self.engine.eval_mode(), torch.no_grad():
            for _ in range(budget):
                logits, cache = next_logits(self.engine.module, prefix, generated, cache)
                token = torch.empty(1, dtype=torch.long, device=self.device)
                if self.rank == 0:
                    sample = (torch.multinomial((logits / temperature).softmax(-1), 1)
                              if temperature > 0 else logits.argmax().reshape(1))
                    token.copy_(sample)
                self.dist.broadcast(token, src=0)
                generated.append(token)
                if token.item() in stop_tokens:
                    break
        return torch.cat(generated).cpu()

    def _train(self, jobs):
        from tensordict import TensorDict
        from training.objectives import job_loss

        def loss_function(index):
            job = jobs[index]
            tokens = job["tokens"].to(self.device)
            prefix = to_device(job["prefix"], self.device)
            logits = completion_logits(self.engine.module, prefix, tokens)
            return job_loss(logits, tokens, job) * job["weight"]

        data = TensorDict({"indices": self.torch.arange(len(jobs))}, batch_size=[len(jobs)])
        with self.engine.train_mode():
            result = self.engine.train_batch(data, loss_function)
        norm = float(result["metrics"]["grad_norm"])
        loss = result["metrics"]["loss"]
        if not self.torch.isfinite(self.torch.tensor([loss, norm])).all().item():
            raise FloatingPointError("Non-finite GameHunter loss or FSDP gradient norm")
        return {"loss": loss, "grad_norm": norm}

    def _save(self, target, step, distributed):
        if distributed:
            self.engine.save_checkpoint(str(Path(target) / "verl"), global_step=step)
        module = self.engine.module
        state = gather_student_state(module)
        error = [None]
        if self.rank == 0:
            try:
                write_student_adapter(module.module, state, self.formatter.processor, target,
                                      self.base_id, self.revision)
            except Exception as exc:
                error[0] = f"{type(exc).__name__}: {exc}"
        self.dist.broadcast_object_list(error, src=0, group=self.control)
        if error[0] is not None:
            raise RuntimeError(f"Could not export student adapter: {error[0]}")
