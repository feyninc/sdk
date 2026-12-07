"""Renderers and ready-made training loops on top of `feyn.tune` training clients.

    from feyn.tune.recipes import SFTConfig, load_conversations, split_heldout, train_sft

These run anywhere a `TrainingClient` exists: in your script against a Feyn run,
or on the training server itself for managed jobs (`POST /v1/tune/runs` with a `job`).
"""

from feyn.tune.recipes.data import load_conversations, normalize_conversation, split_heldout
from feyn.tune.recipes.renderers import (
    ImageProcessor,
    TrainOnWhat,
    get_image_processor,
    get_renderer,
    get_tokenizer,
    recommended_renderer_name,
)
from feyn.tune.recipes.sft import SFTConfig, SFTResult, pick_renderer, train_sft
from feyn.tune.recipes.supervised import compute_mean_nll, conversation_to_datum, get_lr

__all__ = [
    "ImageProcessor",
    "SFTConfig",
    "SFTResult",
    "TrainOnWhat",
    "compute_mean_nll",
    "conversation_to_datum",
    "get_image_processor",
    "get_lr",
    "get_renderer",
    "get_tokenizer",
    "load_conversations",
    "normalize_conversation",
    "pick_renderer",
    "recommended_renderer_name",
    "split_heldout",
    "train_sft",
]
