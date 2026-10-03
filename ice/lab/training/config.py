"""
ice/lab/training/config.py
===========================
QLoRA / LoRA training configuration — fully typed, validated, and
serialisable.

Design principles:
  - All values have explicit types and validated ranges.
  - Default profile is OOM-safe on a free T4 (16 GB VRAM, ~14 GB usable).
  - Training never touches base-model weights; only LoRA adapter parameters.
  - No hyperparameter search — the user or a future Phase 5 can sweep.
  - Deterministic seed is mandatory and always recorded in the candidate manifest.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Version sentinel — bumped when the schema changes in a breaking way
# ---------------------------------------------------------------------------
TRAINING_CONFIG_SCHEMA_VERSION = "1.0"
COMPATIBLE_TRAINING_SCHEMA_VERSIONS = ["1.0"]


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class BitsAndBytesConfig:
    """4-bit quantisation for QLoRA. Requires bitsandbytes >= 0.41."""
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"   # or "bfloat16" on A100
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_quant_type: str = "nf4"          # "nf4" | "fp4"

    def validate(self) -> None:
        assert self.bnb_4bit_quant_type in ("nf4", "fp4"), \
            f"bnb_4bit_quant_type must be 'nf4' or 'fp4', got {self.bnb_4bit_quant_type!r}"
        assert self.bnb_4bit_compute_dtype in ("float16", "bfloat16"), \
            f"bnb_4bit_compute_dtype must be float16 or bfloat16"


@dataclass
class LoRAConfig:
    """
    LoRA adapter configuration.
    Only adapter parameters are trained; base model weights stay frozen.
    """
    r: int = 16                                  # rank
    lora_alpha: int = 32                         # scaling factor
    lora_dropout: float = 0.05
    bias: str = "none"                           # "none" | "all" | "lora_only"
    task_type: str = "CAUSAL_LM"
    # Modules to target — Qwen2.5 attention projection names
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    def validate(self) -> None:
        assert self.r >= 1, f"LoRA rank must be >= 1, got {self.r}"
        assert self.lora_alpha >= 1, f"lora_alpha must be >= 1, got {self.lora_alpha}"
        assert 0.0 <= self.lora_dropout <= 0.5, \
            f"lora_dropout must be in [0, 0.5], got {self.lora_dropout}"
        assert self.bias in ("none", "all", "lora_only"), \
            f"bias must be 'none', 'all', or 'lora_only', got {self.bias!r}"
        assert len(self.target_modules) >= 1, "target_modules must not be empty"


@dataclass
class TrainingArguments:
    """
    Core training hyper-parameters.
    Designed to fit on a free T4 (15 GB usable VRAM) with Qwen2.5-1.5B-Instruct.
    """
    output_dir: str = "./checkpoints"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8       # effective batch = 2 * 8 = 16
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"            # memory-efficient optimizer
    save_steps: int = 50
    logging_steps: int = 10
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    fp16: bool = True                          # T4 supports fp16 but not bf16
    bf16: bool = False
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 1024
    seed: int = 42
    dataloader_num_workers: int = 0            # safer in Colab
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001

    def validate(self) -> None:
        assert self.num_train_epochs >= 1, "num_train_epochs must be >= 1"
        assert self.per_device_train_batch_size >= 1
        assert self.gradient_accumulation_steps >= 1
        assert 0.0 < self.learning_rate < 1.0, \
            f"learning_rate out of range: {self.learning_rate}"
        assert self.max_seq_length >= 64, \
            f"max_seq_length too short: {self.max_seq_length}"
        assert self.early_stopping_patience >= 1
        assert not (self.fp16 and self.bf16), "fp16 and bf16 cannot both be True"
        assert self.lr_scheduler_type in (
            "linear", "cosine", "constant", "constant_with_warmup"
        ), f"Unknown lr_scheduler_type: {self.lr_scheduler_type!r}"


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class Phase4TrainingConfig:
    """
    Complete Phase 4 training configuration.
    Serialised into candidate_manifest.json for full reproducibility.
    """
    schema_version: str = TRAINING_CONFIG_SCHEMA_VERSION
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    training_mode: str = "QLoRA"               # "QLoRA" | "LoRA"
    bundle_path: str = ""                       # set at runtime
    bundle_hash: str = ""                       # SHA-256 of the bundle ZIP
    bundle_version: str = ""
    output_candidate_dir: str = "./candidate"
    bnb: BitsAndBytesConfig = field(default_factory=BitsAndBytesConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    training: TrainingArguments = field(default_factory=TrainingArguments)
    # Dataset split fractions
    validation_fraction: float = 0.10
    max_train_examples: Optional[int] = None   # None = use all
    # HuggingFace token — NEVER stored in the config file or bundle
    # Retrieved at runtime from Colab userdata or env var HF_TOKEN
    hf_token_source: str = "colab_userdata"    # "colab_userdata" | "env_HF_TOKEN" | "none"

    def validate(self) -> None:
        assert self.schema_version in COMPATIBLE_TRAINING_SCHEMA_VERSIONS, \
            f"Unknown schema_version: {self.schema_version!r}"
        assert self.training_mode in ("QLoRA", "LoRA"), \
            f"training_mode must be 'QLoRA' or 'LoRA', got {self.training_mode!r}"
        assert 0.0 < self.validation_fraction < 0.5, \
            f"validation_fraction must be in (0, 0.5), got {self.validation_fraction}"
        assert self.hf_token_source in ("colab_userdata", "env_HF_TOKEN", "none"), \
            f"Unknown hf_token_source: {self.hf_token_source!r}"
        self.bnb.validate()
        self.lora.validate()
        self.training.validate()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Ensure no token ever leaks into serialised form
        d.pop("hf_token", None)
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Phase4TrainingConfig":
        bnb = BitsAndBytesConfig(**d.pop("bnb", {}))
        lora = LoRAConfig(**d.pop("lora", {}))
        training = TrainingArguments(**d.pop("training", {}))
        cfg = Phase4TrainingConfig(**d)
        cfg.bnb = bnb
        cfg.lora = lora
        cfg.training = training
        return cfg

    @staticmethod
    def default_t4() -> "Phase4TrainingConfig":
        """Return the OOM-safe T4 default config for Qwen2.5-1.5B-Instruct."""
        return Phase4TrainingConfig()
