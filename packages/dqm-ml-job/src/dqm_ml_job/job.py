"""Dataset job orchestrator for end-to-end data quality assessment.

This module contains the DatasetJob class that orchestrates the complete
pipeline: data loading, metric computation, and result persistence.
"""

from collections.abc import Sequence
import difflib
import fnmatch
from io import TextIOWrapper
import itertools
import logging
from pathlib import Path
import sys
from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.api.gap_processor import GapProcessor
from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.api.processor import Processor
from dqm_ml_core.models.dataloaders import PairsConfig, SeriesConfig
from dqm_ml_core.models.global_ import ComputeConfig
from dqm_ml_core.utils.matching import has_pattern, resolve_include_exclude
import numpy as np
import pyarrow as pa
from tqdm import tqdm

from dqm_ml_job.dataloaders import DataLoader, DataSelection
from dqm_ml_job.missing_columns import SelectionColumns
from dqm_ml_job.outputwriter import OutputWriter
from dqm_ml_job.pairs import resolve_pairs
from dqm_ml_job.series import SERIES_METRICS, SeriesSelection, check_series_columns, sample_columns
from dqm_ml_job.threads import ThreadPools

logger = logging.getLogger(__name__)


def _tqdm_file() -> TextIOWrapper | None:
    """File object for tqdm bars that writes to the controlling terminal.

    When the process is attached to an interactive terminal, tqdm draws to
    ``/dev/tty`` so the bars never enter a redirected/piped stderr and
    therefore never pollute pipeline log files. When there is no controlling
    terminal (CI, redirect, no pty), returns None and bars fall back to
    ``sys.stderr`` (previous behavior).
    """
    try:
        return Path("/dev/tty").open("w")
    except OSError:
        return None


_TQDM_FILE = _tqdm_file()


class DatasetJob:
    """Orchestrates the end-to-end data quality assessment process.

    The job handles:
    1. Plugin discovery and component initialization.
    2. Sample selection discovery via DataLoaders.
    3. Streaming execution: Iterating over selections and batches to
       compute features and metrics.
    4. Result persistence via OutputWriters.
    5. Comparison metrics (deltas) between discovered datasets.
    """

    def __init__(
        self,
        dataloaders: dict[str, DataLoader],
        features_processors: dict[str, FeaturesProcessor] | None = None,
        metrics_processors: dict[str, MetricsProcessor] | None = None,
        gap_processors: dict[str, GapProcessor] | None = None,
        features_output: OutputWriter | None = None,
        progress_bar: bool = True,
        threads: int | None = None,
        errors_by_interface: dict[str, Any] | None = None,
        compute_seed: int | None = None,
        compute_device: str = "cpu",
        compute_max_memory: str | None = None,
        pairs: PairsConfig | None = None,
        compute_by_interface: dict[str, ComputeConfig] | None = None,
        series: dict[str, SeriesConfig] | None = None,
    ) -> None:
        """Initialize the pipeline components.

        Args:
            dataloaders: Map of initialized DataLoader instances.
            features_processors: Map of feature extraction processors.
            metrics_processors: Map of metric computation processors.
            gap_processors: Map of domain gap processors.
            features_output: Optional writer for persisting per-sample features.
            progress_bar: Whether to display execution progress in the terminal.
            threads: Root ``compute.threads``: the CPU cap while the loaders read (None: no cap).
            errors_by_interface: Per-interface error configuration.
            compute_seed: Seed of the processors when ``compute_by_interface`` is not given.
            compute_device: Device of the processors when ``compute_by_interface`` is not given.
            compute_max_memory: Optional max memory string (e.g. "2GB") for features flushing.
            pairs: The selection pairs the gap processors compare (None: every pair).
            compute_by_interface: The resolved compute settings of each interface
                (``features``, ``metrics``, ``gap``): seed, device and threads of
                its processors.
            series: The ``series`` block of each series loader, by loader name: its
                selections are read as Series, one row per Sample.
        """
        # We initialize loaded plugin elements
        self.dataloaders = dataloaders
        self.features_processors = features_processors or {}
        self.metrics_processors = metrics_processors or {}
        self.gap_processors = gap_processors or {}
        self.features_output = features_output
        self.progress_bar = progress_bar
        self.threads = threads
        self.errors_by_interface = errors_by_interface or {}
        self.compute_max_memory = compute_max_memory
        self.pairs = pairs
        self.series = {name: config for name, config in (series or {}).items() if name in dataloaders}
        self._loader_of_selection: dict[str, str] = {}  # selection name -> loader name, set by _discover_selections
        self._absent_columns: dict[str, dict[str, list[str]]] = {}  # selection -> processor -> missing inputs

        # First: a Series processor learns the channels of each loader here, before naming its outputs.
        self._check_series_loaders()
        self._resolve_output_columns()
        self._check_id_columns()
        self._analyze_processor_columns()
        self._check_unique_processor_names()
        self._check_unique_generated_columns()

        # Inject per-interface errors into processors
        self._inject_per_interface_errors()

        # Inject compute config into processors
        seed = compute_seed if compute_seed is not None else 42
        default = ComputeConfig().model_copy(update={"seed": seed, "device": compute_device, "threads": threads})
        self._inject_per_interface_compute(compute_by_interface or {}, default)
        self._check_loader_batch_sizes()
        uses_threads = threads is not None or any(c.threads for c in (compute_by_interface or {}).values())
        self._pools = ThreadPools() if uses_threads else None

        logger.info(
            f"DQM job pipeline initialized will process "
            f"{len(self.dataloaders)} loaders, "
            f"{len(self.features_processors) + len(self.metrics_processors) + len(self.gap_processors)} processors, "
            f"{1 if self.features_output else 0} output writers"
        )

    @property
    def all_processors(self) -> dict[str, Processor]:
        """Return all processors across all interfaces."""
        return {
            **self.features_processors,
            **self.metrics_processors,
            **self.gap_processors,
        }

    def _resolve_output_columns(self) -> None:
        """Resolve features_output include/exclude columns from the output writer config."""
        self.features_output_include = None
        self.features_output_exclude = None
        if not self.features_output:
            return
        self.features_output_include = self.features_output.columns or None
        self.features_output_exclude = getattr(self.features_output, "exclude", None)

    def _check_id_columns(self) -> None:
        """Refuse an output ``exclude`` matching an id column; record the loader → id column map.

        Raises:
            ValueError: If ``features.outputs.exclude`` matches a loader's ``id_column``.
        """
        self.id_columns = {
            name: str(loader.id_column)
            for name, loader in self.dataloaders.items()
            if getattr(loader, "id_column", None)
        }
        # On a series loader the Features rows are Samples, identified by the Series id.
        self.id_columns.update({name: series.series_id_column for name, series in self.series.items()})
        self._selection_id_column: str | None = None
        if not self.features_output:
            return
        for name, column in self.id_columns.items():
            if self.features_output_exclude and not resolve_include_exclude(
                None, self.features_output_exclude, [column]
            ):
                raise ValueError(
                    f"features.outputs.exclude matches the id_column '{column}' of loader '{name}': the id column "
                    "is always written to the features output; remove it from exclude"
                )
        if hasattr(self.features_output, "id_columns"):
            self.features_output.id_columns = dict(self.id_columns)

    def _analyze_processor_columns(self) -> None:
        """Collect needed input columns, generated features, and generated metrics from all processors."""
        self.needed_input_columns = []
        self.generated_features = []
        self.generated_metrics = []
        self._has_wildcard_columns = False
        for proc in self.all_processors.values():
            cols = proc.needed_columns()
            self.needed_input_columns.extend(cols)
            if not self._has_wildcard_columns:
                self._has_wildcard_columns = any(has_pattern(c) for c in cols)

        for proc in self.features_processors.values():
            self.generated_features.extend(proc.generated_features())

        for proc in self.metrics_processors.values():
            self.generated_metrics.extend(proc.generated_metrics())

        self.needed_input_columns = list(dict.fromkeys(self.needed_input_columns))
        self.generated_features = list(dict.fromkeys(self.generated_features))
        self.generated_metrics = list(dict.fromkeys(self.generated_metrics))

        if self._has_wildcard_columns:
            # An empty list reads every column: adding the output columns would project to them.
            self.needed_input_columns = []
            return

        if not self.features_output_include:
            return
        for col in self.features_output_include:
            if has_pattern(col):
                continue
            if col not in self.generated_features:
                logger.info(f"Adding required output column '{col}' to input columns")
                self.needed_input_columns.insert(0, col)

    def _check_unique_processor_names(self) -> None:
        """Fail at config time when a processor name is reused across sections.

        Processor names key the per-processor metric accumulation and the
        ordered processor list; a duplicate would silently drop one
        processor and overwrite another's statistics.

        Raises:
            ValueError: If a name appears in two of the
                features/metrics/gap sections.
        """
        seen: dict[str, str] = {}
        for section in ("features", "metrics", "gap"):
            for name in getattr(self, f"{section}_processors"):
                if name in seen:
                    raise ValueError(
                        f"processor name '{name}' is used in both the "
                        f"'{seen[name]}' and '{section}' sections; processor "
                        f"names must be unique across features/metrics/gap"
                    )
                seen[name] = section

    def _check_unique_generated_columns(self) -> None:
        """Fail at config time when two features processors emit one column.

        Two processors writing the same column into ``batch_features``
        would silently overwrite each other (last writer wins); raise a
        clear error naming both processors and the column instead.

        Raises:
            ValueError: If two features processors generate the same
                output column name.
        """
        owners: dict[str, str] = {}
        for name, proc in self.features_processors.items():
            for col in proc.generated_columns():
                if col in owners:
                    raise ValueError(
                        f"features processors '{owners[col]}' and '{name}' both "
                        f"generate the column '{col}'; features processors must "
                        f"emit unique output column names"
                    )
                owners[col] = name

    @staticmethod
    def _get_interface_for_processor(processor: Processor) -> str | None:
        """Determine which interface a processor belongs to.

        Args:
            processor: The processor instance.

        Returns:
            Interface name ("features", "metrics", "gap") or None if unknown.
        """
        if isinstance(processor, FeaturesProcessor):
            return "features"
        elif isinstance(processor, MetricsProcessor):
            return "metrics"
        elif isinstance(processor, GapProcessor):
            return "gap"
        return None

    def _inject_per_interface_errors(self) -> None:
        """Inject per-interface errors into processors based on their interface."""
        for proc in self.all_processors.values():
            interface = self._get_interface_for_processor(proc)
            if interface and interface in self.errors_by_interface:
                proc.errors_config = self.errors_by_interface[interface]

    def _inject_per_interface_compute(self, by_interface: dict[str, ComputeConfig], default: ComputeConfig) -> None:
        """Give each processor the device, seed and threads of its interface, and the largest loader batch size."""
        self._threads_by_processor: dict[int, int | None] = {}
        sizes = [getattr(loader, "batch_size", None) for loader in self.dataloaders.values()]
        batch_size = max((int(size) for size in sizes if isinstance(size, int)), default=None)
        for proc in self.all_processors.values():
            proc.compute_batch_size = batch_size
            compute = by_interface.get(self._get_interface_for_processor(proc) or "", default)
            proc.compute_device = compute.device
            proc.compute_threads = compute.threads
            proc.compute_seed = compute.seed
            self._threads_by_processor[id(proc)] = compute.threads

    def _check_loader_batch_sizes(self) -> None:
        """Let every processor check its settings against each loader's configured ``batch_size``."""
        for loader_name, loader in self.dataloaders.items():
            size = getattr(loader, "batch_size", None)
            if not isinstance(size, int):
                continue
            for proc in self.all_processors.values():
                proc.check_loader_batch_size(loader_name, size)

    def _check_series_loaders(self) -> None:
        """Let every processor check its settings against each loader, with or without ``series``.

        Also refuses the reserved ``series`` name in a job with a series loader.

        Raises:
            ValueError: If a processor is named ``series`` in a job with a series loader.
        """
        for loader_name in self.dataloaders:
            if loader_name not in self.series:
                for proc in self.all_processors.values():
                    proc.check_row_loader(loader_name)
        if not self.series:
            return
        if SERIES_METRICS in self.all_processors:
            raise ValueError(
                f"processor name '{SERIES_METRICS}' is reserved in a job with a series loader: the metrics output "
                "holds the Series counts under it; rename the processor"
            )
        for loader_name, series in self.series.items():
            for proc in self.all_processors.values():
                proc.check_series_loader(loader_name, series)

    def _data_columns(self, loader_name: str) -> list[str] | None:
        """The columns of a loader's batches as the processors receive them: Sample columns on a series loader."""
        columns: list[str] | None = getattr(self.dataloaders.get(loader_name), "data_columns", None)
        series = self.series.get(loader_name)
        if columns is None or series is None:
            return columns
        check_series_columns(loader_name, columns, series)
        return sample_columns(columns, series)

    def _use_threads(self, proc: Processor | None = None) -> None:
        """Size the thread pools for ``proc``'s interface, or for the loaders (root) when None."""
        if self._pools is not None:
            self._pools.use(self.threads if proc is None else self._threads_by_processor.get(id(proc), self.threads))

    def get_ordered_processors(self) -> list[Processor]:
        """Return the list of all processors in dependency order.

        Processors that generate columns (via ``generated_features()`` or
        ``generated_columns()``) are placed before processors that depend on
        those columns (via ``needed_columns()``).  This ensures, for example,
        that an ``image_embedding`` processor that produces the ``embedding``
        column runs before a ``domain_gap`` processor that consumes it,
        regardless of the order in which they appear in the YAML config.
        """
        processors = list(self.all_processors.values())
        if len(processors) <= 1:
            return processors

        dep_on = self._build_dependency_graph(processors)
        return self._topological_sort(processors, dep_on)

    @staticmethod
    def _register_generated_columns(
        processors: list[Processor],
    ) -> dict[str, set[int]]:
        """Build a mapping from column names to the processor indices that generate them.

        Args:
            processors: List of metric processors.

        Returns:
            Dict mapping column names to sets of processor indices.
        """
        generated_by: dict[str, set[int]] = {}
        for i, p in enumerate(processors):
            if hasattr(p, "generated_features"):
                for col in p.generated_features():
                    generated_by.setdefault(col, set()).add(i)
        return generated_by

    @staticmethod
    def _resolve_dependency_col(
        col: str,
        generated_names: list[str],
        generated_by: dict[str, set[int]],
        exclude_idx: int,
    ) -> set[int]:
        """Resolve processor dependencies for a required column.

        Matches the column pattern against generated column names and returns
        indices of processors that produce matching columns (excluding self).

        Args:
            col: Required column name (may contain fnmatch patterns).
            generated_names: List of all column names generated by any processor.
            generated_by: Mapping from column name to set of processor indices.
            exclude_idx: Index of the processor requesting the dependency (excluded).

        Returns:
            Set of processor indices that generate matching columns.
        """
        matching_cols = fnmatch.filter(generated_names, col) if has_pattern(col) else [col]
        deps: set[int] = set()
        for gen_col in matching_cols:
            for gen_idx in generated_by.get(gen_col, ()):
                if gen_idx != exclude_idx:
                    deps.add(gen_idx)
        return deps

    @staticmethod
    def _build_dependency_graph(processors: list[Processor]) -> list[set[int]]:
        """Build a dependency graph from a list of processors.

        Args:
            processors: List of processors.

        Returns:
            List of sets where dep_on[i] contains indices of processors
            that processor i depends on.
        """
        generated_by = DatasetJob._register_generated_columns(processors)
        generated_names = list(generated_by.keys())
        dep_on: list[set[int]] = [set() for _ in processors]
        for i, p in enumerate(processors):
            for col in p.needed_columns():
                dep_on[i] |= DatasetJob._resolve_dependency_col(col, generated_names, generated_by, i)

        return dep_on

    @staticmethod
    def _topological_sort(processors: list[Processor], dep_on: list[set[int]]) -> list[Processor]:
        """Topological sort of processors using Kahn's algorithm.

        Args:
            processors: List of processors.
            dep_on: Dependency graph as produced by _build_dependency_graph.

        Returns:
            Processors in dependency order.
        """
        ordered: list[Processor] = []
        remaining = set(range(len(processors)))
        while remaining:
            ready = {i for i in remaining if not (dep_on[i] & remaining)}
            if not ready:
                ready = {min(remaining)}
            for i in sorted(ready):
                ordered.append(processors[i])
                remaining.remove(i)
        return ordered

    def describe(self, selections: list[DataSelection]) -> None:
        """Log a summary of the execution plan, including selections and metrics."""
        total = len(self.all_processors)
        logger.info(f"Executing dqm-ml-job on {len(selections)} selections, using {total} processors ")

        for selection in selections:
            logger.info(f"  Selection: {selection.name} -> {selection}")

        for proc_name, proc in self.all_processors.items():
            logger.info(f"  Processor: {proc_name} -> {proc}")
            logger.info(f"    Needed columns: {proc.needed_columns()}")
            if isinstance(proc, FeaturesProcessor):
                logger.info(f"    Generated features: {proc.generated_features()}")
            elif isinstance(proc, MetricsProcessor):
                logger.info(f"    Generated metrics: {proc.generated_metrics()}")

    def _discover_selections(self) -> list[DataSelection]:
        """Discover all sample selections from all configured dataloaders.

        Returns:
            List of DataSelection instances.

        Raises:
            ValueError: If two selections have the same name.
        """
        all_selections: list[DataSelection] = []
        loaders_of: dict[str, list[str]] = {}
        for loader_name, loader in self.dataloaders.items():
            series = self.series.get(loader_name)
            for selection in loader.get_selections():
                if series is not None:
                    selection = SeriesSelection(selection, series, loader_name)  # noqa: PLW2901
                all_selections.append(selection)
                loaders_of.setdefault(selection.name, []).append(loader_name)
        self._loader_of_selection = {name: loaders[0] for name, loaders in loaders_of.items()}
        for name, loaders in loaders_of.items():
            if len(loaders) > 1:
                raise ValueError(
                    f"selection name '{name}' is given by loaders {loaders}: "
                    "selection names must be unique, rename a loader"
                )
        return all_selections

    def _produced_columns(self, available: list[str]) -> dict[str, str]:
        """Map each column the features processors produce to the processor producing it.

        Input patterns are matched against ``available``, as they are matched
        against the batch columns at run time.

        Args:
            available: The columns of the loaders' data.

        Returns:
            Column name → processor name.
        """
        produced: dict[str, str] = {}
        for name, proc in self.features_processors.items():
            for col in [*proc.generated_features(), *proc.generated_columns_in(available)]:
                produced.setdefault(col, name)
        return produced

    def _loader_columns(self) -> list[list[str]] | None:
        """Return the columns of each loader's data, or None when a loader does not report them."""
        per_loader: list[list[str] | None] = [self._data_columns(name) for name in self.dataloaders]
        if not per_loader or any(columns is None for columns in per_loader):
            return None
        return [columns or [] for columns in per_loader]

    def _check_input_columns_exist(self) -> None:
        """Check every processor's ``columns.input`` and ``columns.exclude`` against the data, at startup.

        A column written by name in ``columns.input`` (not a pattern) must be
        in the data of at least one loader or produced by a features
        processor, whatever the error policies: the job stops otherwise. A
        column present in some loaders only is checked per selection (see
        :meth:`_selection_columns`). A pattern or an ``exclude`` entry
        matching no column logs a warning; the job stops when a processor is
        left with no column to read. No check when a loader does not report
        its columns.

        Raises:
            ValueError: Naming the processor and the column, with the
                available columns and the closest name; or naming the
                processor left with no column.
        """
        per_loader = self._loader_columns()
        if per_loader is None:
            return
        available = list(dict.fromkeys(col for columns in per_loader for col in columns))
        produced = self._produced_columns(available)
        for name, proc in self.all_processors.items():
            known = [*available, *(col for col, owner in produced.items() if owner != name)]
            for column in proc.input_columns or []:
                if has_pattern(column) or column in known:
                    continue
                close = difflib.get_close_matches(column, known, n=1)
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                raise ValueError(
                    f"[{name}] input column '{column}' is in no loader's data and no features processor "
                    f"produces it{hint}; available columns: {', '.join(known)}"
                )
            self._check_patterns_match(name, proc, known)

    @staticmethod
    def _check_patterns_match(name: str, proc: Processor, known: list[str]) -> None:
        """Warn on a pattern or ``exclude`` entry matching no column; stop when no column is left.

        Args:
            name: The processor name.
            proc: The processor.
            known: The columns of the loaders' data and those the other features processors produce.

        Raises:
            ValueError: If the processor's columns resolve to no column at all.
        """
        include = proc.input_columns or []
        for pattern in include:
            if has_pattern(pattern) and not fnmatch.filter(known, pattern):
                logger.warning(f"[{name}] columns.input pattern '{pattern}' matches no column")
        candidates = resolve_include_exclude(include or None, None, known)
        for entry in proc.exclude_columns or []:
            if not fnmatch.filter(candidates, entry):
                logger.warning(f"[{name}] columns.exclude entry '{entry}' matches no column")
        if not proc.resolve_input(known):
            raise ValueError(
                f"[{name}] no column left to read (columns.input: {include}, columns.exclude: "
                f"{proc.exclude_columns or []}); available columns: {', '.join(known)}"
            )

    def _selection_columns(
        self, all_selections: list[DataSelection], ordered_processors: list[Processor]
    ) -> dict[str, SelectionColumns]:
        """Check each selection's data against the processors' named input columns.

        A loader reporting its columns (``data_columns``) is checked here, at
        startup; a selection of a loader that does not report them is checked
        on its first batch. A missing column follows ``on_missing_column``
        (see :mod:`dqm_ml_job.missing_columns`).

        Args:
            all_selections: The selections of every loader.
            ordered_processors: All processors in dependency order.

        Returns:
            The input columns of the processors on each selection, by selection name.

        Raises:
            ValueError: Under ``fail_fast``, naming the processor, the selection and the column.
        """
        inputs = {proc.name: proc.input_columns for proc in ordered_processors}
        result: dict[str, SelectionColumns] = {}
        for selection in all_selections:
            loader_name = self._loader_of_selection.get(selection.name, "")
            columns = self._data_columns(loader_name)
            plan = SelectionColumns(selection.name, loader_name, list(columns or []), inputs)
            if columns is not None:
                plan.plan(ordered_processors)
            result[selection.name] = plan
        return result

    def _compute_selection_metrics(
        self,
        selection_name: str,
        batches_metrics_array: dict[str, Any],
        metrics_processors: Sequence[MetricsProcessor | GapProcessor],
        plan: SelectionColumns | None = None,
    ) -> dict[str, Any]:
        """Compute dataset-level metrics for a single selection.

        Args:
            selection_name: Name of the selection.
            batches_metrics_array: Accumulated batch metrics, namespaced
                per processor ({processor name: {metric: array}}).
            metrics_processors: List of processors.
            plan: The processors' input columns on the selection (None: every processor computes).

        Returns:
            Dictionary of per-processor namespaced dataset metrics.
        """
        dataset_metrics: dict[str, Any] = {}
        metrics_iter = (
            tqdm(metrics_processors, desc="metrics", position=1, leave=False, file=_TQDM_FILE or sys.stderr)
            if self.progress_bar
            else metrics_processors
        )
        for metric in metrics_iter:
            if plan is not None and not plan.runs(metric):
                continue
            if logging.getLogger().level == logging.DEBUG:
                logger.debug(f"Metric computation {metric.__class__.__name__} for dataselection {selection_name}")
            subtree = batches_metrics_array.get(metric.name, {})
            self._use_threads(metric)
            try:
                dataset_metrics[metric.name] = metric.compute(batch_metrics=subtree)
            except Exception as exc:
                if plan is None or not plan.guards(metric):
                    raise
                plan.drop(metric, exc, [])
            if logging.getLogger().level == logging.DEBUG:
                logger.debug(f"Available metrics  {list(dataset_metrics.keys())}")
        return dataset_metrics

    def run(self) -> tuple[dict[Any, dict[str, Any]], pa.Table | None]:
        """Execute the job on all discovered sample selections.

        This is the main entry point for execution. It iterates through every
        selection found by the loaders, computes statistics, and finally
        calculates deltas between datasets.

        Returns:
            A tuple containing:
                - Mapping of selection names to their per-processor
                  metric dictionaries ({processor name: {metric: value}}).
                - pyarrow Table containing all computed deltas.
        """
        ordered_processors = self.get_ordered_processors()
        all_selections = self._discover_selections()
        if all_selections:
            self._check_input_columns_exist()
        plans = self._selection_columns(all_selections, ordered_processors)
        selection_pairs = resolve_pairs(self.pairs, [selection.name for selection in all_selections])

        self.describe(all_selections)

        dataselection_metrics_list: dict[Any, dict[str, Any]] = {}
        job_iter = (
            tqdm(all_selections, desc="selection", position=0, file=_TQDM_FILE or sys.stderr)
            if self.progress_bar
            else all_selections
        )

        for selection in job_iter:
            selection_name = selection.name
            logger.info(f"Processing selection '{selection_name}'")

            self._selection_id_column = getattr(selection, "id_column", None)
            selection_decoders = getattr(selection, "decoders", {})
            selection_series = selection.series if isinstance(selection, SeriesSelection) else None
            for proc in ordered_processors:
                proc.use_selection(selection_name)
                proc.use_id_column(self._selection_id_column)
                proc.use_decoders(selection_decoders)
                proc.use_series(selection_series)
            selection.bootstrap(self.needed_input_columns)
            plan = plans[selection_name]
            with plan.applied(ordered_processors):
                batches_metrics_array = self._compute_batches_metrics(
                    selection_name, selection, ordered_processors, plan
                )
                metrics_and_gap: list[MetricsProcessor | GapProcessor] = [
                    *self.metrics_processors.values(),
                    *self.gap_processors.values(),
                ]
                dataset_metrics = self._compute_selection_metrics(
                    selection_name, batches_metrics_array, metrics_and_gap, plan
                )
            plan.report()
            if isinstance(selection, SeriesSelection):
                dataset_metrics[SERIES_METRICS] = selection.counts.as_metrics(selection.series.sample)
            dataselection_metrics_list[selection_name] = dataset_metrics
            self._absent_columns[selection_name] = plan.absent

            # Reset processor state between selections — processors like
            # RepresentativenessProcessor cache per-selection state (e.g.
            # quantile bin edges).  Without a reset those cached values
            # leak across selections and produce NaN/incorrect results
            # when the next selection's distribution differs from the first
            # one that was processed.  See AGENTS.md for background.
            for proc in ordered_processors:
                proc.reset()

        gap_list = list(self.gap_processors.values())
        delta_metrics_table = self._compute_delta_metrics(gap_list, dataselection_metrics_list, selection_pairs)

        if self.features_output and hasattr(self.features_output, "flush"):
            self.features_output.flush()

        return dataselection_metrics_list, delta_metrics_table

    @staticmethod
    def _to_pa_array(value: Any, key: str) -> pa.Array:
        """Convert a delta metric value to PyArrow array.

        Args:
            value: The value to convert (float, int, str, np.ndarray, or pa.Array).
            key: The metric name for error logging.

        Returns:
            PyArrow array containing the value.

        Raises:
            TypeError: If the value type is not supported.
        """
        if isinstance(value, pa.Array):
            return value
        elif isinstance(value, (int, float, np.number)):
            return pa.array([float(value)])
        elif isinstance(value, str):
            return pa.array([value])
        elif isinstance(value, np.ndarray):
            return pa.array([value.tolist()])
        else:
            logger.error(f"Cannot convert delta metric '{key}' to pa.Array: type={type(value)}")
            raise TypeError(f"Unsupported delta metric type: {type(value)} for key '{key}'")

    def _compute_delta_metrics(
        self,
        metrics_processors: Sequence[GapProcessor],
        dataselection_metrics_list: dict[str, dict[str, Any]],
        selection_pairs: list[tuple[str, str]] | None = None,
    ) -> pa.Table | None:
        """Compute comparison metrics between every unique pair of sample selections.

        Builds a single table with one row per (pair, metric) combination.
        Different metric processors may produce different columns; missing
        values are padded with nulls via ``pa.concat_tables``.

        Args:
            metrics_processors: List of processors capable of computing deltas.
            dataselection_metrics_list: Map of selection names to their metrics.
            selection_pairs: The (source, target) pairs to compare (None: every pair).

        Returns:
            A pyarrow Table with one row per (pair, metric) combination.
        """
        selection_combinations = (
            list(itertools.combinations(dataselection_metrics_list, 2)) if selection_pairs is None else selection_pairs
        )
        tables = self._build_delta_tables(selection_combinations, dataselection_metrics_list, metrics_processors)

        if not tables:
            return None

        return pa.concat_tables(tables, promote_options="default")

    def _build_delta_tables(
        self,
        selection_combinations: list[tuple[str, str]],
        dataselection_metrics_list: dict[str, dict[str, Any]],
        metrics_processors: Sequence[GapProcessor],
    ) -> list[pa.Table]:
        """Build one table per selection pair and metric processor.

        Args:
            selection_combinations: Selection pairs to compare.
            dataselection_metrics_list: Map of selection names to their metrics.
            metrics_processors: Processors capable of computing deltas.

        Returns:
            Delta tables, one row per pair and processor.
        """
        tables: list[pa.Table] = []
        for source, target in selection_combinations:
            tables.extend(
                self._build_pair_tables(
                    source,
                    target,
                    dataselection_metrics_list[source],
                    dataselection_metrics_list[target],
                    metrics_processors,
                )
            )
        return tables

    def _build_pair_tables(
        self,
        source: str,
        target: str,
        src_metrics: dict[str, Any],
        tgt_metrics: dict[str, Any],
        metrics_processors: Sequence[GapProcessor],
    ) -> list[pa.Table]:
        """Build the delta tables for one selection pair.

        Each processor receives only its own subtree of the source and
        target metrics.  When more than one gap processor is configured,
        metric columns get the processor-name prefix so rows from
        different processors remain attributable; single-processor
        configs keep today's column names.

        Args:
            source: Source selection name.
            target: Target selection name.
            src_metrics: Source selection metrics ({processor: {...}}).
            tgt_metrics: Target selection metrics ({processor: {...}}).
            metrics_processors: Processors capable of computing deltas.

        Returns:
            One table per processor that produced delta metrics.
        """
        tables: list[pa.Table] = []
        prefix_columns = len(metrics_processors) > 1
        for metric in metrics_processors:
            if metric.name not in src_metrics or metric.name not in tgt_metrics:
                continue  # the processor skipped one of the selections (an input column it lacks)
            src_subtree = src_metrics[metric.name]
            tgt_subtree = tgt_metrics[metric.name]
            try:
                delta_metrics = metric.compute_delta(src_subtree, tgt_subtree)
            except Exception as exc:
                lacking = {sel: self._absent_columns.get(sel, {}).get(metric.name) for sel in (source, target)}
                if not any(lacking.values()):
                    raise
                without = ", ".join(f"'{sel}' without {cols}" for sel, cols in lacking.items() if cols)
                logger.warning(
                    f"[{metric.name}] cannot compare '{source}' and '{target}' ({without}): {exc}; "
                    "no result for this pair"
                )
                continue
            if not delta_metrics:
                continue
            if prefix_columns:
                delta_metrics = {f"{metric.name}_{key}": value for key, value in delta_metrics.items()}
            tables.append(self._delta_row_table(delta_metrics, source, target))
        return tables

    def _delta_row_table(
        self,
        delta_metrics: dict[str, Any],
        source: str,
        target: str,
    ) -> pa.Table:
        """Convert one processor's delta metrics into a one-row table.

        Args:
            delta_metrics: Flat metric values returned by a processor.
            source: Source selection name.
            target: Target selection name.

        Returns:
            A one-row table including the selection names.
        """
        row = {key: self._to_pa_array(value, key) for key, value in delta_metrics.items()}
        row["selection_source"] = pa.array([source])
        row["selection_target"] = pa.array([target])
        return pa.table(row)

    def _process_batch(
        self,
        batch: Any,
        ordered_processors: list[Processor],
        metrics_processors: list[MetricsProcessor],
        gap_processors: list[GapProcessor],
        plan: SelectionColumns | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute features and batch-level metrics for a single batch.

        Two-phase dispatch:
        1. Extract data from the batch using the interface-specific method.
        2. Compute batch-level metrics only for metrics and gap processors.

        A processor computing without missing input columns that fails gives
        no result for the selection; the job carries on with the others.

        Args:
            batch: Input data batch.
            ordered_processors: All processors in dependency order.
            metrics_processors: List of metric processors.
            gap_processors: List of gap processors.
            plan: The processors' input columns on the selection (None: every processor computes).

        Returns:
            Tuple of (batch_features, batch_metrics).  ``batch_metrics``
            is namespaced per processor ({processor name: {metric:
            array}}) so instances never overwrite each other.
        """
        batch_features: dict[str, Any] = {}
        batch_metrics: dict[str, Any] = {}

        # Phase 1: Extract data from batch (interface-specific method)
        for proc in ordered_processors:
            if plan is not None and not plan.runs(proc):
                continue
            self._use_threads(proc)
            try:
                if isinstance(proc, FeaturesProcessor):
                    batch_features.update(proc.compute_features(batch, prev_features=batch_features))
                elif isinstance(proc, MetricsProcessor):
                    batch_features.update(proc.select_columns(batch, prev_features=batch_features))
                elif isinstance(proc, GapProcessor):
                    batch_features.update(proc.select_features(batch, prev_features=batch_features))
            except Exception as exc:
                if plan is None or not plan.guards(proc):
                    raise
                plan.drop(proc, exc, ordered_processors)

        # Phase 2: Batch-level metric aggregation (only metrics and gap),
        # namespaced per processor so instances never overwrite each other.
        aggregators: list[MetricsProcessor | GapProcessor] = [*metrics_processors, *gap_processors]
        for proc in aggregators:
            if plan is not None and not plan.runs(proc):
                continue
            self._use_threads(proc)
            try:
                batch_metrics[proc.name] = proc.compute_batch_metric(batch_features)
            except Exception as exc:
                if plan is None or not plan.guards(proc):
                    raise
                plan.drop(proc, exc, ordered_processors)

        if logging.getLogger().level == logging.DEBUG:
            m_keys, m_features = (
                list(batch_metrics.keys()),
                list(batch_features.keys()),
            )
            logger.debug(f"Available batch_metrics {m_keys} - features {m_features}")

        return batch_features, batch_metrics

    def _accumulate_source_features(
        self,
        batch: Any,
        features_accumulator: dict[str, list[Any]],
        feature_array_size: int,
    ) -> int:
        """Accumulate source dataset columns into the features accumulator.

        Args:
            batch: Input data batch.
            features_accumulator: Dict accumulating feature lists.
            feature_array_size: Current memory usage estimate.

        Returns:
            Updated feature_array_size.
        """
        if self.features_output is None:
            return feature_array_size

        available = batch.column_names
        keep = resolve_include_exclude(
            self.features_output_include,
            self.features_output_exclude,
            available,
        )
        # A literal include may name a generated feature: those are written by
        # _accumulate_generated_features, so keep only the batch columns here.
        keep = [col for col in keep if col in available]
        id_column = self._selection_id_column
        if id_column and id_column in available and id_column not in keep:
            keep = [id_column, *keep]

        for col_name in keep:
            col_data = batch.column(col_name)
            if col_name not in features_accumulator:
                features_accumulator[col_name] = []
            features_accumulator[col_name].append(col_data)
            feature_array_size += col_data.get_total_buffer_size()
        return feature_array_size

    def _accumulate_generated_features(
        self,
        batch: Any,
        batch_features: dict[str, Any],
        batch_metrics: dict[str, Any],
        features_accumulator: dict[str, list[Any]],
        feature_array_size: int,
    ) -> int:
        """Accumulate generated features into the features accumulator.

        Args:
            batch: Input data batch (used to identify source columns).
            batch_features: Features generated by processors.
            batch_metrics: Per-processor metrics generated by processors
                ({processor name: {metric: array}}).
            features_accumulator: Dict accumulating feature lists.
            feature_array_size: Current memory usage estimate.

        Returns:
            Updated feature_array_size.
        """
        if self.features_output is None:
            return feature_array_size

        # Generated features are always included in the output.
        # The include/exclude filter applies only to source columns
        # (handled in _accumulate_source_features).
        source_cols = set(batch.schema.names)
        metric_keys = {key for metrics in batch_metrics.values() for key in metrics}

        for k, v in batch_features.items():
            if k in metric_keys or k in source_cols:
                continue
            if k not in features_accumulator:
                features_accumulator[k] = []
            features_accumulator[k].append(v)
            feature_array_size += v.get_total_buffer_size()
        return feature_array_size

    def _maybe_flush_features(
        self,
        selection_name: str,
        features_accumulator: dict[str, list[Any]],
        feature_array_size: int,
        part_index: int,
        memory_threshold: int,
    ) -> int:
        """Flush features to disk if memory threshold is exceeded.

        Args:
            selection_name: Name of the current sample selection.
            features_accumulator: Dict accumulating feature lists (mutated in place on flush).
            feature_array_size: Current memory usage estimate.
            part_index: Current chunk index.
            memory_threshold: Memory threshold in bytes.

        Returns:
            Updated part_index (incremented if flush occurred).
        """
        if feature_array_size <= memory_threshold or not self.features_output:
            return part_index

        logger.info(f"Memory threshold reached ({feature_array_size / 1024**2:.1f}MB). Flushing chunk {part_index}")
        features_chunk: dict[str, Any] = {}
        for k, v_list in features_accumulator.items():
            features_chunk[k] = pa.concat_arrays(v_list)

        self._inject_selection_column(selection_name, features_chunk)
        self.features_output.write_table(selection_name, features_chunk, part_index)
        features_accumulator.clear()
        return part_index + 1

    def _write_remaining_features(
        self,
        selection_name: str,
        features_accumulator: dict[str, list[Any]],
        part_index: int,
    ) -> None:
        """Concatenate and write remaining features that were never flushed.

        Args:
            selection_name: Name of the current sample selection.
            features_accumulator: Dict accumulating feature lists.
            part_index: Current chunk index.
        """
        if not self.features_output or not features_accumulator:
            return

        features_array: dict[str, Any] = {}
        for k, v_list in features_accumulator.items():
            features_array[k] = pa.concat_arrays(v_list)

        self._inject_selection_column(selection_name, features_array)
        self.features_output.write_table(selection_name, features_array, part_index)

    @staticmethod
    def _concatenate_accumulator(
        accumulator: dict[str, dict[str, list[Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Concatenate per-processor lists of arrays into single arrays."""
        return {
            proc_name: {k: pa.concat_arrays(v) for k, v in metrics.items()}
            for proc_name, metrics in accumulator.items()
        }

    def _compute_batches_metrics(
        self,
        selection_name: str,
        selection: DataSelection,
        ordered_processors: list[Processor],
        plan: SelectionColumns | None = None,
    ) -> dict[str, Any]:
        """Process all batches to compute intermediate statistics and features.

        Memory Management:
        - Batch-level statistics (`batch_metrics`) are accumulated in lists
          and concatenated once the selection is complete.
        - Per-sample features are also accumulated in memory before being
          passed to the OutputWriter.
        - NOTE: For large datasets, accumulation can lead to high memory
          usage. Future versions will implement disk-flushing (chunking).

        Args:
            selection_name: Name of the current sample selection.
            selection: The selection iterator.
            ordered_processors: All processors in dependency order.
            plan: The processors' input columns on the selection, checked on the
                first batch when the loader does not report its columns (None:
                every processor computes).

        Returns:
            Dictionary of per-processor concatenated statistics arrays.
        """
        batch_metrics_accumulator: dict[str, dict[str, list[Any]]] = {}
        features_accumulator: dict[str, list[Any]] = {}
        feature_array_size = 0
        part_index = 0

        compute_max_memory = getattr(self, "compute_max_memory", None)
        memory_threshold = self._parse_memory_string(compute_max_memory) if compute_max_memory else 512 * 1024 * 1024

        dataloader_iter = (
            tqdm(
                selection,
                desc="batches",
                position=1,
                leave=False,
                total=selection.get_nb_batches(),
                file=_TQDM_FILE or sys.stderr,
            )
            if self.progress_bar
            else selection
        )

        self._use_threads()
        unchecked = plan is not None and getattr(self.dataloaders.get(plan.loader), "data_columns", None) is None
        for batch in dataloader_iter:
            logger.debug(f"[DEBUG] _compute_batches_metrics: {selection_name} batch columns = {batch.schema.names}")
            if plan is not None and unchecked:
                plan.columns = list(batch.schema.names)
                plan.plan(ordered_processors)
                unchecked = False
            metrics_list = [proc for proc in ordered_processors if isinstance(proc, MetricsProcessor)]
            gap_list = [proc for proc in ordered_processors if isinstance(proc, GapProcessor)]
            batch_features, batch_metrics = self._process_batch(batch, ordered_processors, metrics_list, gap_list, plan)
            self._use_threads()  # the next batch is read under the root value

            for proc_name, metrics in batch_metrics.items():
                proc_accumulator = batch_metrics_accumulator.setdefault(proc_name, {})
                for k, v in metrics.items():
                    proc_accumulator.setdefault(k, []).append(v)

            feature_array_size = self._accumulate_source_features(batch, features_accumulator, feature_array_size)
            feature_array_size = self._accumulate_generated_features(
                batch,
                batch_features,
                batch_metrics,
                features_accumulator,
                feature_array_size,
            )
            part_index = self._maybe_flush_features(
                selection_name,
                features_accumulator,
                feature_array_size,
                part_index,
                memory_threshold,
            )
            if part_index > 0:
                feature_array_size = 0

        for name in plan.dropped if plan is not None else ():
            batch_metrics_accumulator.pop(name, None)  # no result on this selection
            proc = self.features_processors.get(name)
            for column in proc.generated_columns() if proc is not None else []:
                features_accumulator.pop(column, None)
        batches_metrics_array = self._concatenate_accumulator(batch_metrics_accumulator)
        self._write_remaining_features(selection_name, features_accumulator, part_index)

        return batches_metrics_array

    def _parse_memory_string(self, memory_str: str) -> int:
        """Parse memory string (e.g., "2GB", "500MB") to bytes.

        Args:
            memory_str: Memory string to parse.

        Returns:
            Memory in bytes.
        """
        memory_str = memory_str.strip().upper()
        if memory_str.endswith("GB"):
            return int(float(memory_str[:-2]) * 1024 * 1024 * 1024)
        elif memory_str.endswith("MB"):
            return int(float(memory_str[:-2]) * 1024 * 1024)
        elif memory_str.endswith("KB"):
            return int(float(memory_str[:-2]) * 1024)
        elif memory_str.endswith("B"):
            return int(float(memory_str[:-1]))
        else:
            # Assume it's in bytes
            return int(memory_str)

    def _inject_selection_column(self, selection_name: str, features: dict[str, Any]) -> None:
        """Inject the selection column into a features dict.

        Adds the selection name as a column so the output parquet contains a
        ``selection`` column identifying which selection each row originates from.

        Args:
            selection_name: Name of the current sample selection (loader name).
            features: Mutable dict of column_name -> pa.Array to inject into.
        """
        if not self.features_output:
            return
        if not features:
            return

        sample = next(iter(features.values()))
        features["selection"] = pa.array([selection_name] * len(sample))
