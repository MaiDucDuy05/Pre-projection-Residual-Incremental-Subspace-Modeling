"""PRISM: Pre-projection Residual Incremental Subspace Modeling for Exemplar-Free CLIP-CIL."""

from .backbones import (
    encode_image,
    extract_features,
    load_hf_openai_clip,
    load_open_clip_as_hf,
    load_openai_clip,
)
from .classifier import PRISM, TEXT_GATE_MODES
from .datasets import (
    CILSplits,
    DATASET_LOADERS,
    DEFAULT_INCREMENTS,
    LAMDA_ARCHIVES,
    build_cil_datasets,
    ensure_lamda_archive,
    make_cil_splits,
    make_random_class_order,
)
from .evaluate import evaluate_cil_stream, format_markdown_report, run_cil_experiment
from .phase1 import (
    PRISMLoRAConfig,
    PRISMLoRALinear,
    adapt_first_session,
    attach_prism_lora,
    detach_prism_lora,
)
from .prompts import (
    CLIP18_PROMPT_TEMPLATES,
    CLIP80_PROMPT_TEMPLATES,
    CLIP_DOMAIN_PROMPT_TEMPLATES,
    PROMPT_PRESETS,
    extract_clip_text_features,
    get_clean_class_names,
    get_clip_prompt_templates,
)
from .tta import TTA_MODES, make_tta_views, tta_num_views

__all__ = [
    "CLIP18_PROMPT_TEMPLATES",
    "CLIP80_PROMPT_TEMPLATES",
    "CLIP_DOMAIN_PROMPT_TEMPLATES",
    "CILSplits",
    "DATASET_LOADERS",
    "DEFAULT_INCREMENTS",
    "LAMDA_ARCHIVES",
    "PRISM",
    "PRISMLoRAConfig",
    "PRISMLoRALinear",
    "PROMPT_PRESETS",
    "TEXT_GATE_MODES",
    "TTA_MODES",
    "adapt_first_session",
    "attach_prism_lora",
    "build_cil_datasets",
    "detach_prism_lora",
    "encode_image",
    "ensure_lamda_archive",
    "evaluate_cil_stream",
    "extract_clip_text_features",
    "extract_features",
    "format_markdown_report",
    "get_clean_class_names",
    "get_clip_prompt_templates",
    "load_hf_openai_clip",
    "load_open_clip_as_hf",
    "load_openai_clip",
    "make_cil_splits",
    "make_random_class_order",
    "make_tta_views",
    "run_cil_experiment",
    "tta_num_views",
]
