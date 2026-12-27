from __future__ import annotations

from .base import (
    ModelBase, TextModel, MmprojModel, ModelType,
    logger,
    get_model_architecture, LazyTorchTensor,
)
from typing import Type


__all__ = [
    "ModelBase", "TextModel", "MmprojModel", "ModelType",
    "get_model_architecture", "LazyTorchTensor", "logger",
    "get_model_class", "print_registered_models",
]


TEXT_MODEL_MAP: dict[str, str] = {
    "DFlashDraftModel": "qwen",
    "DFlash2DraftModel": "qwen",
    "Qwen3DSparkModel": "qwen",
    "DSparkDraftModel": "qwen",
    "DSparkSpeculator": "qwen",
    "Qwen4ExpForCausalLM": "qwen4exp",
    "Qwen4ExpForConditionalGeneration": "qwen4exp",
    "Qwen4MoeForCausalLM": "qwen4exp",
    "Qwen4MoeForConditionalGeneration": "qwen4exp",
    "Qwen4ForCausalLM": "qwen4exp",
    "Qwen4ForConditionalGeneration": "qwen4exp",
}


MMPROJ_MODEL_MAP: dict[str, str] = {
    "Qwen4ExpForConditionalGeneration": "qwen4exp",
    "Qwen4MoeForConditionalGeneration": "qwen4exp",
    "Qwen4ForConditionalGeneration": "qwen4exp",
}


def get_model_class(name: str, mmproj: bool = False) -> Type[ModelBase]:
    """Dynamically import and return a model class by its HuggingFace architecture name."""
    relevant_map = MMPROJ_MODEL_MAP if mmproj else TEXT_MODEL_MAP
    if name not in relevant_map:
        raise NotImplementedError(f"Architecture {name!r} not supported!")
    module_name = relevant_map[name]
    __import__(f"conversion.{module_name}")
    model_type = ModelType.MMPROJ if mmproj else ModelType.TEXT
    return ModelBase._model_classes[model_type][name]


def print_registered_models() -> None:
    logger.error("TEXT models:")
    for name in sorted(TEXT_MODEL_MAP.keys()):
        logger.error(f"  - {name}")
    logger.error("MMPROJ models:")
    for name in sorted(MMPROJ_MODEL_MAP.keys()):
        logger.error(f"  - {name}")
