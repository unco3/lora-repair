"""lora-repair: Zero-retraining closed-form post-hoc catastrophic forgetting repair for PEFT LoRAs."""

from lora_repair.covariance import (
    DEFAULT_GENERAL_PROMPTS,
    collect_base_covariances,
    load_covariance_cache,
    save_covariance_cache,
)
from lora_repair.repair import (
    PRESETS,
    repair_lora_state_dict,
    repair_peft_adapter,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PRESETS",
    "DEFAULT_GENERAL_PROMPTS",
    "collect_base_covariances",
    "save_covariance_cache",
    "load_covariance_cache",
    "repair_lora_state_dict",
    "repair_peft_adapter",
]
