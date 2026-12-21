"""Key paths of the job configuration.

A key path names one configuration key at one placement, the way a user
writes it: ``compute.threads``, ``features.compute.device``,
``features.processors[image_features].laplacian_kernel``,
``metrics.processors[distribution].columns.input``,
``dataloaders.loaders[].split.by``. A processor list item is labelled by
its ``type``; any other list item by ``[]``.

``schema_key_paths`` lists every path the configuration accepts, with
processors placed only in the interface whose registry runs them.
``config_key_paths`` lists the paths a given configuration sets.
"""

from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from dqm_ml_core.models.config import JobConfig
from dqm_ml_core.models.processors import ProcessorConfig
from pydantic import BaseModel

PLACEMENT = {
    "features": (
        "angle",
        "fourier",
        "image_features",
        "image_embedding",
        "pca",
        "series_features",
        "text_embedding",
        "text_hashing",
        "text_tokens",
        "tsne",
    ),
    "metrics": (
        "completeness",
        "representativeness",
        "diversity",
        "distribution",
    ),
    "gap": ("domain_gap",),
}
"""Processor labels each interface runs."""


def _literal(model: type[BaseModel], field: str) -> str | None:
    info = model.model_fields.get(field)
    if info is None or get_origin(info.annotation) is not Literal:
        return None
    return str(get_args(info.annotation)[0])


def _models_of(annotation: Any) -> list[type[BaseModel]]:
    """The configuration models an annotation can hold (unions, lists, optionals unwrapped)."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _models_of(get_args(annotation)[0])
    if origin in (Union, UnionType, list, tuple, dict):
        return [model for arg in get_args(annotation) if arg is not NoneType for model in _models_of(arg)]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return []


def processor_label(model: type[BaseModel]) -> str:
    """The processor's ``type``."""
    return str(_literal(model, "type"))


ANY_KEY = "*"
"""Path segment standing for the user-chosen key of a mapping (a column name, …)."""


PROCESSOR_MODELS: dict[str, type[BaseModel]] = {processor_label(m): m for m in _models_of(ProcessorConfig)}
"""Processor configuration model by label."""


def _is_list(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _is_list(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return any(_is_list(arg) for arg in get_args(annotation))
    return origin is list


def _is_dict(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _is_dict(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return any(_is_dict(arg) for arg in get_args(annotation))
    return origin is dict


def _item_path(path: str, annotation: Any) -> str:
    """Where the keys of a field's items go: ``path[]`` for a list, ``path.*`` for a mapping."""
    if _is_dict(annotation):
        return f"{path}.{ANY_KEY}"
    return f"{path}[]" if _is_list(annotation) else path


def _walk_processors(path: str, interface: str) -> set[str]:
    """The keys of every processor an interface accepts, under ``path[<label>]``."""
    paths: set[str] = set()
    for label in PLACEMENT[interface]:
        paths |= _walk_model(PROCESSOR_MODELS[label], f"{path}[{label}]", None)
    return paths


def _walk_model(model: type[BaseModel], prefix: str, interface: str | None) -> set[str]:
    paths: set[str] = set()
    for name, info in model.model_fields.items():
        key = info.alias or name
        path = f"{prefix}.{key}" if prefix else key
        paths.add(path)
        if key == "processors" and interface:
            paths |= _walk_processors(path, interface)
            continue
        sub_interface = key if key in PLACEMENT and not prefix else None
        for sub in _models_of(info.annotation):
            paths |= _walk_model(sub, _item_path(path, info.annotation), sub_interface)
    return paths


def schema_key_paths() -> set[str]:
    """Every key path the job configuration accepts."""
    return _walk_model(JobConfig, "", None)


def schema_leaf_paths() -> set[str]:
    """The accepted key paths that hold a value, not a block of keys."""
    paths = schema_key_paths()
    parents = {path.rsplit(".", 1)[0].removesuffix(f".{ANY_KEY}") for path in paths if "." in path}
    return {path for path in paths if path not in parents and f"{path}[]" not in parents}


def _walk_dict(value: dict[str, Any], path: str, paths: set[str], keyed: set[str]) -> None:
    for key, sub in value.items():
        name = ANY_KEY if path in keyed else key
        sub_path = f"{path}.{name}" if path else str(name)
        paths.add(sub_path)
        _walk_value(sub, sub_path, paths, keyed)


def _list_item_path(path: str, item: dict[str, Any]) -> str:
    """``processors[<label>]`` for a processor, ``path[]`` for any other list item."""
    if path.endswith("processors") and "type" in item:
        return f"{path}[{item['type']}]"
    return f"{path}[]"


def _walk_value(value: Any, path: str, paths: set[str], keyed: set[str]) -> None:
    if isinstance(value, dict):
        _walk_dict(value, path, paths, keyed)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                _walk_value(item, _list_item_path(path, item), paths, keyed)


def config_key_paths(config: dict[str, Any]) -> set[str]:
    """The key paths a configuration sets (only paths the configuration accepts)."""
    accepted = schema_key_paths()
    keyed = {path.split(f".{ANY_KEY}.")[0] for path in accepted if f".{ANY_KEY}." in path}
    paths: set[str] = set()
    _walk_value(config, "", paths, keyed)
    return paths & accepted
