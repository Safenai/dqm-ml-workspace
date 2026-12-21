"""Command-line interface for DQM job execution.

This module provides CLI functions for parsing arguments and running
data quality assessment jobs from YAML configuration files.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, cast

from dqm_ml_core import PluginLoadedRegistry
from dqm_ml_core.models.config import JobConfig
from dqm_ml_core.models.global_ import ComputeConfig, ErrorsConfig
from dqm_ml_core.models.interfaces import FeaturesInterfaceConfig, GapInterfaceConfig, MetricsInterfaceConfig
import pyarrow as pa
from pydantic import BaseModel
import yaml

from dqm_ml_job.dataloaders.id_column import warn_no_id_column
from dqm_ml_job.job import DatasetJob
from dqm_ml_job.outputwriter import OutputWriter
from dqm_ml_job.utils.suggest import suggest_closest as _suggest_closest_type

logger = logging.getLogger(__name__)


def _merge_errors(global_errors: ErrorsConfig | None, interface_errors: BaseModel | None) -> ErrorsConfig:
    """The interface's errors config: the root one with the interface's explicit keys on top."""
    return (global_errors or ErrorsConfig()).merged_with(interface_errors)


def parse_args(arg_list: list[str] | None) -> Any:
    """Parse command line arguments for the DQM job.

    Args:
        arg_list: List of arguments (default: sys.argv[1:]).

    Returns:
        The parsed Namespace object.
    """
    parser = argparse.ArgumentParser(
        prog="dqm-ml",
        description="DQM-ML Job client",
        epilog="for more information see README",
    )

    parser.add_argument(
        "-p",
        "--process-config",
        type=str,
        nargs="+",
        required=True,
        help="configuration files to execute",
    )

    parser.add_argument(
        "--save-config",
        type=str,
        help="Path to save the resolved configuration",
    )

    # TODO add parameters to pass directly files / directory as inputs for loaders
    args = parser.parse_args(arg_list)

    return args


# TODO get parameters, logs, ...
def execute(arg_list: list[str] | None = None) -> None:
    """Main CLI entry point for executing DQM jobs from YAML configurations.

    Args:
        arg_list: List of command line arguments (default: sys.argv[1:]).
    """
    args = parse_args(arg_list)
    config: dict[str, Any] = {}

    for config_file in args.process_config:
        logger.debug("Executing job from config file: %s", config_file)

        # CLI: the user names the file to open, with their own permissions
        with Path(config_file).open() as stream:  # NOSONAR(S8707)
            try:
                config_content = yaml.safe_load(stream)
                config.update(config_content)
            except yaml.YAMLError as exc:
                logger.error("Fail to part job configuration: %s", config_file)
                print(exc)
                return

    # if we succeed to load all config files, run the job

    # Optionally save the resolved configuration
    if args.save_config:
        logger.debug("Saving resolved configuration to: %s", args.save_config)
        # CLI: the user names the file to open, with their own permissions
        with Path(args.save_config).open("w") as stream:  # NOSONAR(S8707)
            yaml.safe_dump(config, stream)

    run(config)


ENCODERS_INSTALL_HINT = 'install dqm-ml-encoders (pip install "dqm-ml[encoders]")'

ENCODER_TYPES = ("angle", "fourier", "pca", "series_features", "text_hashing", "text_tokens", "tsne")
"""Features processor types provided by dqm-ml-encoders, for the install hint."""

DEPRECATED_TYPES = {"features_embeddings": "image_embedding"}
"""Former processor type names, still accepted with a warning: former name -> current name."""


def _unknown_type_error(component_name: str, proc_name: str, comp_type: str, registry: dict[str, Any]) -> ValueError:
    """Return the error for a type missing from the registry.

    Args:
        component_name: The name of the component type (for the message).
        proc_name: Processor name.
        comp_type: The configured type.
        registry: The registry the type was looked up in.

    Returns:
        An install hint for a type provided by dqm-ml-encoders, else an
        invalid-type error with the closest installed type.
    """
    label = f"{component_name.capitalize()} '{proc_name}'"
    if comp_type in ENCODER_TYPES:
        return ValueError(f"{label} has type '{comp_type}', which is not installed; {ENCODERS_INSTALL_HINT}")
    suggestion = _suggest_closest_type(comp_type, registry)
    hint = f"; did you mean '{suggestion}'?" if suggestion else ""
    return ValueError(f"{label} has invalid type '{comp_type}'{hint}")


def _init_components_from_list(
    processor_list: list[dict[str, Any]],
    registry: dict[str, Any],
    component_name: str,
) -> dict[str, Any]:
    """Initialize components from a list of processor configs (new format).

    Each item in the list must have a 'name' and 'type' field.

    Args:
        processor_list: List of component configuration dicts.
        registry: The registry containing the component classes.
        component_name: The name of the component type (for error messages).

    Returns:
        A dictionary mapping component names to initialized instances.
    """
    components = {}
    for comp_config in processor_list:
        proc_name = comp_config.get("name")
        if not proc_name:
            raise ValueError(f"Configuration for {component_name} must contain 'name'")
        if "type" not in comp_config:
            raise ValueError(f"Configuration for {component_name} '{proc_name}' must contain 'type'")
        comp_type = comp_config["type"]
        if comp_type in DEPRECATED_TYPES:
            logger.warning(
                "[%s] type '%s' is deprecated and will be removed in the next release; use '%s'",
                proc_name,
                comp_type,
                DEPRECATED_TYPES[comp_type],
            )
            comp_type = DEPRECATED_TYPES[comp_type]
            comp_config = {**comp_config, "type": comp_type}
        if comp_type not in registry:
            raise _unknown_type_error(component_name, proc_name, comp_type, registry)
        components[proc_name] = registry[comp_type](name=proc_name, config=comp_config)
    return components


def _init_dataloaders(validated: JobConfig, compute: ComputeConfig) -> dict[str, Any]:
    """Initialize the loaders from the validated config.

    Args:
        validated: The validated job configuration.
        compute: The resolved compute configuration.

    Returns:
        A dict mapping loader names to initialized instances.
    """
    dataloaders_registry = PluginLoadedRegistry.get_dataloaders_registry()
    dataloader_dicts = [loader.model_dump(by_alias=True) for loader in validated.dataloaders.loaders]
    # A loader without its own storage reads through dataloaders.storage, else the root storage.
    default_storage = validated.dataloaders.storage or validated.storage
    dl_storage = default_storage.model_dump(by_alias=True) if default_storage else None
    for dl in dataloader_dicts:
        series = dl.pop("series", None)
        if series is not None:
            dl["batch_size"] = series["read_window"]  # one read size on a series loader
        if dl.get("id_column") is None:
            if series is None:  # a series loader is identified by its series_id_column
                warn_no_id_column(dl["name"])
        elif dl["id_column"] is False:
            dl["id_column"] = None  # no id column, on purpose: read as a loader without one, without the warning
        dl["threads"] = compute.threads
        if validated.errors:
            dl["errors"] = validated.errors.model_dump(exclude_unset=True)
        if dl_storage and not dl.get("storage"):
            dl["storage"] = dl_storage
    return _init_components_from_list(dataloader_dicts, dataloaders_registry, "loader")


def _init_interfaces(
    validated: JobConfig,
) -> tuple[dict[str, dict[str, Any]], dict[str, OutputWriter | None]]:
    """Initialize processors and output writers for all interfaces.

    Args:
        validated: The validated job configuration.

    Returns:
        A tuple of (processors, outputs) dicts keyed by interface kind.
    """
    registries = {
        "features": PluginLoadedRegistry.get_features_registry(),
        "metrics": PluginLoadedRegistry.get_metrics_registry(),
        "gap": PluginLoadedRegistry.get_gap_registry(),
    }
    outputs_registry = PluginLoadedRegistry.get_outputwriter_registry()
    processors: dict[str, dict[str, Any]] = {}
    outputs: dict[str, OutputWriter | None] = {}
    for name, registry in registries.items():
        interface = getattr(validated, name, None)
        storage = _resolve_storage(validated, interface)
        processors[name] = _init_processors_from_interface(interface, registry)
        kind = name if name != "gap" else "delta"
        outputs[kind] = _init_interface_outputs(interface, outputs_registry, kind, storage)
    return processors, outputs


def _init_output_writer(
    name: str,
    path: str,
    columns: list[str] | None,
    outputs_registry: dict[str, Any],
    exclude: list[str] | None = None,
    storage: dict[str, Any] | None = None,
) -> OutputWriter | None:
    """Initialize a single output writer from interface outputs config.

    Args:
        name: Name for the writer instance.
        path: Output path from the interface outputs config.
        columns: Optional list of columns to include.
        outputs_registry: Registry of available writer types.
        exclude: Optional list of columns to exclude.
        storage: Storage config dict to inject into the writer (optional).

    Returns:
        An initialized OutputWriter instance, or None if no writer type is available.
    """
    writer_type = "parquet"
    if writer_type not in outputs_registry:
        logger.warning("Output writer type '%s' not found in registry", writer_type)
        return None
    writer_config: dict[str, Any] = {"path_pattern": path, "columns": columns or [], "exclude": exclude or []}
    if storage:
        writer_config["storage"] = storage
    return cast(OutputWriter, outputs_registry[writer_type](name=name, config=writer_config))


def _init_interface_outputs(
    interface_config: FeaturesInterfaceConfig | MetricsInterfaceConfig | GapInterfaceConfig | None,
    outputs_registry: dict[str, Any],
    kind: str,
    storage: dict[str, Any] | None = None,
) -> OutputWriter | None:
    """Initialize the output writer for a given interface.

    Args:
        interface_config: The validated interface configuration.
        outputs_registry: Registry of available writer types.
        kind: The kind of interface ('features', 'metrics', or 'gap').
        storage: Storage config dict to inject into the writer (optional).

    Returns:
        An initialized OutputWriter instance, or None.
    """
    if interface_config is None or interface_config.outputs is None:
        return None
    path = interface_config.outputs.path
    columns: list[str] | None = None
    if hasattr(interface_config.outputs, "include") and interface_config.outputs.include:
        columns = interface_config.outputs.include
    exclude: list[str] | None = None
    if hasattr(interface_config.outputs, "exclude") and interface_config.outputs.exclude:
        exclude = interface_config.outputs.exclude
    return _init_output_writer(kind, path, columns, outputs_registry, exclude, storage)


def _resolve_compute_config(validated: JobConfig) -> ComputeConfig:
    """Resolve the compute config, providing defaults if not specified."""
    if validated.compute:
        return validated.compute
    return ComputeConfig()


def _cuda_available() -> bool:
    """Whether torch is installed and sees a GPU."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _check_cuda(level: str, device: str | None) -> None:
    """Refuse an explicit ``cuda`` at ``level`` when no GPU is available."""
    if device == "cuda" and not _cuda_available():
        raise ValueError(f"{level}: cuda is set but no GPU is available; set cpu or auto")


def _check_devices(validated: JobConfig) -> None:
    """Fail at startup on an explicit ``cuda`` without a GPU, naming the level that asked for it."""
    _check_cuda("compute.device", validated.compute.device if validated.compute else None)
    for name in ("features", "metrics", "gap"):
        interface = getattr(validated, name)
        if interface is None:
            continue
        _check_cuda(f"{name}.compute.device", getattr(interface.compute, "device", None))
        for processor in interface.processors or []:
            model = getattr(processor, "model", None)
            _check_cuda(f"{name}.processors[{processor.name}].model.device", getattr(model, "device", None))


def _compute_by_interface(validated: JobConfig) -> dict[str, ComputeConfig]:
    """The compute settings of each interface: its own keys over the root ones.

    An interface ``compute`` block replaces only the keys it sets. ``device:
    auto`` below the root inherits; at the root it picks ``cuda`` when a GPU
    is available, else ``cpu``.
    """
    root = _resolve_compute_config(validated)
    if root.device == "auto":
        root = root.model_copy(update={"device": "cuda" if _cuda_available() else "cpu"})
    resolved = {}
    for name in ("features", "metrics", "gap"):
        interface = getattr(validated, name)
        block = interface.compute if interface else None
        update = {key: getattr(block, key) for key in block.model_fields_set} if block else {}
        if update.get("device") == "auto":
            del update["device"]
        resolved[name] = root.model_copy(update=update)
    return resolved


def _resolve_storage(validated: JobConfig, interface: Any) -> dict[str, Any] | None:
    """Resolve storage config, with the interface override taking precedence."""
    if interface and interface.storage:
        return dict(interface.storage.model_dump(by_alias=True))
    if validated.storage:
        return validated.storage.model_dump(by_alias=True)
    return None


def _configure_logging(compute: ComputeConfig) -> None:
    """Configure logging based on the compute log level."""
    if not compute.log_level:
        return
    log_level = compute.log_level.upper()
    level = getattr(logging, log_level)
    logging.basicConfig(level=level)


def _init_processors_from_interface(
    interface: Any,
    registry: dict[str, Any],
) -> dict[str, Any]:
    """Initialize processors from an optional interface config.

    Processors only compute: the loaders read the data and the images, so a
    processor gets no storage settings.

    Args:
        interface: The validated interface config (or None).
        registry: The component registry.

    Returns:
        A dict of name-to-processor instances (empty if interface is None).
    """
    if interface is None:
        return {}
    proc_dicts = [p.model_dump(by_alias=True) for p in interface.processors]
    return _init_components_from_list(proc_dicts, registry, "processor")


def _safe_flush(writer: Any) -> None:
    """Flush a writer if it has a flush method."""
    if writer and hasattr(writer, "flush"):
        writer.flush()


def _build_errors_by_interface(validated: JobConfig) -> dict[str, ErrorsConfig]:
    """Build per-interface error configs by merging global and interface-specific errors.

    Returns:
        Dict mapping interface name to merged ErrorsConfig.
    """
    errors_by_interface: dict[str, ErrorsConfig] = {}
    for name in ("features", "metrics", "gap"):
        interface = getattr(validated, name, None)
        interface_errors = getattr(interface, "errors", None)
        errors_by_interface[name] = _merge_errors(validated.errors, interface_errors)
    return errors_by_interface


def _build_job(
    validated: JobConfig,
    dataloaders: dict[str, Any],
    processors: dict[str, dict[str, Any]],
    outputs: dict[str, OutputWriter | None],
) -> DatasetJob:
    """Construct the DatasetJob from the initialized components."""
    compute = _resolve_compute_config(validated)
    by_interface = _compute_by_interface(validated)
    return DatasetJob(
        dataloaders=dataloaders,
        features_processors=processors["features"],
        metrics_processors=processors["metrics"],
        gap_processors=processors["gap"],
        features_output=outputs["features"],
        progress_bar=compute.progress_bar,
        threads=compute.threads,
        errors_by_interface=_build_errors_by_interface(validated),
        compute_max_memory=by_interface["features"].max_memory,
        pairs=validated.dataloaders.pairs,
        compute_by_interface=by_interface,
        series={loader.name: loader.series for loader in validated.dataloaders.loaders if loader.series},
    )


def _write_outputs(
    validated: JobConfig,
    outputs: dict[str, OutputWriter | None],
    dataselection_metrics_list: dict[Any, dict[str, Any]],
    delta_metrics_table: pa.Table | None,
) -> None:
    """Write and flush the metrics and delta outputs of a job run."""
    metrics_output = outputs["metrics"]
    if metrics_output:
        metrics_output.write_metrics_dict(dataselection_metrics_list)
        _safe_flush(metrics_output)

    delta_output = outputs["delta"]
    if delta_output and delta_metrics_table:
        delta_data = {col: delta_metrics_table.column(col) for col in delta_metrics_table.column_names}
        _enrich_delta_with_pairwise(validated, delta_data, delta_metrics_table)
        delta_output.write_table("delta", delta_data)
        _safe_flush(delta_output)


def _enrich_delta_with_pairwise(
    validated: JobConfig,
    delta_data: dict[str, Any],
    delta_metrics_table: pa.Table,
) -> None:
    """Add a ``source_target`` column to delta data if pairwise output is configured."""
    if not (validated.gap and validated.gap.outputs and getattr(validated.gap.outputs, "pairwise", False)):
        return
    source_target_values = [
        f"{delta_metrics_table.column('selection_source')[i].as_py()}"
        f"_{delta_metrics_table.column('selection_target')[i].as_py()}"
        for i in range(delta_metrics_table.num_rows)
    ]
    delta_data["source_target"] = pa.array(source_target_values)


def run(config: dict[str, Any]) -> None:
    """Execute a job from a validated configuration dictionary.

    The config is validated against JobConfig and must follow the v2 structure:
    - dataloaders: Contains loaders list and optional storage.
    - features: Optional interface with outputs and processors list.
    - metrics: Optional interface with outputs and processors list.
    - gap: Optional interface with outputs and processors list.
    """
    if not config:
        raise ValueError("Job requires a configuration dictionary.")

    validated = JobConfig.model_validate(config)
    compute = _resolve_compute_config(validated)
    _configure_logging(compute)
    _check_devices(validated)

    dataloaders = _init_dataloaders(validated, compute)
    processors, outputs = _init_interfaces(validated)

    job = _build_job(validated, dataloaders, processors, outputs)
    dataselection_metrics_list, delta_metrics_table = job.run()

    _write_outputs(validated, outputs, dataselection_metrics_list, delta_metrics_table)


if __name__ == "__main__":
    execute()
