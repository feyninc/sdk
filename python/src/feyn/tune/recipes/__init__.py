"""Ready-made training loops on top of Tinker clients.

    from feyn.tune.recipes import SFTConfig, load_conversations, split_heldout, train_sft

These run anywhere a Tinker `TrainingClient` exists: in your script against a Feyn run,
or on the box itself for managed jobs (`POST /v1/tune/runs` with a `job`).
"""

from feyn.tune.recipes.data import load_conversations, normalize_conversation, split_heldout
from feyn.tune.recipes.sft import SFTConfig, SFTResult, pick_renderer, train_sft

__all__ = [
    "SFTConfig",
    "SFTResult",
    "load_conversations",
    "normalize_conversation",
    "pick_renderer",
    "split_heldout",
    "train_sft",
]
