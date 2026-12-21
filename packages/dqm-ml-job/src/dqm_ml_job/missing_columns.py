"""What each processor reads on a selection whose data lacks some of its named input columns.

A column a processor names in ``columns.input`` (not a pattern) that the
selection's data does not have, and that no features processor running
before it produces there, follows ``errors.tabular.on_missing_column`` of
the processor's interface:

- ``fail_fast``: the job stops, naming the processor, the selection and the column;
- ``silent_fail``: the processor computes without the missing columns; a
  processor left with no named column, or that cannot compute without
  them, gives no result for that selection. One warning per processor and
  selection names the processor, the selection and the columns.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.api.processor import Processor
from dqm_ml_core.models.global_ import ErrorsConfig
from dqm_ml_core.utils.matching import has_pattern

logger = logging.getLogger(__name__)


def _quoted(columns: Sequence[str], verb: bool = False) -> str:
    names = ", ".join(f"'{column}'" for column in columns)
    if len(columns) == 1:
        return f"input column {names} is" if verb else f"input column {names}"
    return f"input columns {names} are" if verb else f"input columns {names}"


def _policy(proc: Processor) -> str:
    errors = proc.errors_config if isinstance(proc.errors_config, ErrorsConfig) else ErrorsConfig()
    return errors.policy("tabular", "on_missing_column")


@dataclass
class SelectionColumns:
    """The processors' input columns on one selection.

    Attributes:
        selection: The selection name.
        loader: The name of the selection's loader.
        columns: The columns of the selection's data.
        inputs: Each processor's ``columns.input`` as configured, by processor name.
        absent: The named input columns each processor computes without, by processor name.
        dropped: The processors giving no result on the selection.
    """

    selection: str
    loader: str
    columns: list[str]
    inputs: dict[str, list[str]]
    absent: dict[str, list[str]] = field(default_factory=dict)
    dropped: set[str] = field(default_factory=set)
    _active: bool = False

    def _where(self) -> str:
        return f"the data of selection '{self.selection}' (loader '{self.loader}')"

    def plan(self, ordered: Sequence[Processor]) -> None:
        """Find, in dependency order, the named input columns each processor lacks; apply the policy.

        Args:
            ordered: All processors in dependency order.

        Raises:
            ValueError: Under ``fail_fast``, naming the processor, the selection and the column.
        """
        columns = list(self.columns)
        self._apply(ordered)
        try:
            for proc in ordered:
                if proc.name in self.dropped:
                    continue
                named = self.inputs.get(proc.name) or []
                missing = [col for col in named if not has_pattern(col) and col not in columns]
                new = [col for col in missing if col not in self.absent.get(proc.name, [])]
                if new:
                    self._lacks(proc, named, missing, new)
                    if proc.name in self.dropped:
                        continue
                    proc.input_columns = [col for col in named if col not in missing]
                if isinstance(proc, FeaturesProcessor):
                    columns.extend(proc.generated_features())
                    columns.extend(proc.generated_columns_in(columns))
        finally:
            if not self._active:
                self._restore(ordered)

    def _lacks(self, proc: Processor, named: list[str], missing: list[str], new: list[str]) -> None:
        """Apply ``on_missing_column`` to a processor lacking ``new`` (among ``missing``) on this selection."""
        lacking = f"[{proc.name}] {_quoted(new, verb=True)} not in {self._where()}"
        if _policy(proc) == "fail_fast":
            raise ValueError(f"{lacking} (errors.tabular.on_missing_column: fail_fast)")
        self.absent[proc.name] = missing
        if len(missing) == len(named):
            self.dropped.add(proc.name)
            logger.warning(f"{lacking}: no result for this selection")

    def report(self) -> None:
        """Warn, once the selection is computed, about each processor computed without missing columns."""
        for name, missing in self.absent.items():
            if name not in self.dropped:
                logger.warning(
                    f"[{name}] {_quoted(missing, verb=True)} not in {self._where()}: computed without "
                    f"{'it' if len(missing) == 1 else 'them'}"
                )

    def runs(self, proc: Processor) -> bool:
        """Return True when the processor computes on this selection."""
        return proc.name not in self.dropped

    def guards(self, proc: Processor) -> bool:
        """Return True when a failure of the processor gives no result instead of stopping the job."""
        return proc.name in self.absent and proc.name not in self.dropped

    def drop(self, proc: Processor, exc: Exception, ordered: Sequence[Processor]) -> None:
        """Give no result for ``proc`` on this selection after it failed without its missing columns.

        The processors reading its outputs then lack them: they follow their
        own policy.

        Args:
            proc: The processor that failed.
            exc: Its error.
            ordered: All processors in dependency order.
        """
        self.dropped.add(proc.name)
        missing = self.absent[proc.name]
        logger.warning(
            f"[{proc.name}] {_quoted(missing, verb=True)} not in {self._where()} and {proc.name} cannot "
            f"compute without {'it' if len(missing) == 1 else 'them'} ({exc}): no result for this selection"
        )
        if isinstance(proc, FeaturesProcessor):
            self.plan(ordered)

    def _apply(self, ordered: Sequence[Processor]) -> None:
        for proc in ordered:
            missing = self.absent.get(proc.name)
            if missing:
                proc.input_columns = [col for col in self.inputs.get(proc.name) or [] if col not in missing]

    def _restore(self, ordered: Sequence[Processor]) -> None:
        for proc in ordered:
            if proc.name in self.inputs:
                proc.input_columns = self.inputs[proc.name]

    @contextmanager
    def applied(self, ordered: Sequence[Processor]) -> Iterator[None]:
        """Run the processors without their missing columns, then restore ``columns.input``."""
        self._active = True
        self._apply(ordered)
        try:
            yield
        finally:
            self._active = False
            self._restore(ordered)
