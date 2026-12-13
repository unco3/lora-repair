"""
`lora-repair` — Zero-retraining post-hoc LoRA forgetting repair, capability protection, and merging.
"""

from lora_repair.covariance import (
    ALL_LINEAR_SUFFIXES,
    DEFAULT_GENERAL_PROMPTS,
    collect_base_covariances,
    compress_covariance_to_woodbury,
    is_woodbury_cache,
    load_covariance_cache,
    load_prompts_from_file,
    save_covariance_cache,
)
from lora_repair.repair import (
    PRESETS,
    merge_lora_state_dicts,
    merge_peft_adapters,
    repair_lora_state_dict,
    repair_peft_adapter,
    resolve_adapter_dir,
)
from lora_repair.diagnose import (
    diagnose_adapter,
    optimize_alpha,
)

__version__ = "0.3.0"

__all__ = [
    "ALL_LINEAR_SUFFIXES",
    "DEFAULT_GENERAL_PROMPTS",
    "PRESETS",
    "collect_base_covariances",
    "compress_covariance_to_woodbury",
    "is_woodbury_cache",
    "load_covariance_cache",
    "load_prompts_from_file",
    "save_covariance_cache",
    "repair_lora_state_dict",
    "repair_peft_adapter",
    "merge_lora_state_dicts",
    "merge_peft_adapters",
    "resolve_adapter_dir",
    "diagnose_adapter",
    "optimize_alpha",
    "__version__",
]
