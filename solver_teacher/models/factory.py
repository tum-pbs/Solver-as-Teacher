"""Lazy construction of the supported students."""

from importlib import import_module

_MODELS = {
    "p3d": ("p3d_wrapper", "P3DWrapper"),
    "small_cnn": ("small_cnn", "SmallCNN"),
}


def build_model(config):
    if config.model_name not in _MODELS:
        raise ValueError(
            f"Unknown student {config.model_name!r}; choose one of {sorted(_MODELS)}"
        )
    module, name = _MODELS[config.model_name]
    return getattr(import_module("." + module, __package__), name).from_config(config)
