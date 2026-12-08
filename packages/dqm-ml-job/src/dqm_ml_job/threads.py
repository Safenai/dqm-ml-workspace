"""Process-wide thread pools sized by ``compute.threads``.

``threads`` caps the CPU threads of the job: the pyarrow CPU and I/O pools
and torch's intra-op pool (torch only when it is already imported). An
unset value restores the sizes found when the job started.
"""

import sys

import pyarrow as pa

Sizes = tuple[int, int, int | None]


def _read() -> Sizes:
    torch = sys.modules.get("torch")
    return pa.cpu_count(), pa.io_thread_count(), torch.get_num_threads() if torch else None


class ThreadPools:
    """Switch the pool sizes between the values of the root and the interfaces."""

    def __init__(self) -> None:
        """Record the current sizes as the defaults of unset values."""
        self.defaults = _read()
        self.current = self.defaults

    def use(self, threads: int | None) -> None:
        """Size every pool to ``threads``, or back to the defaults when None.

        Args:
            threads: The ``compute.threads`` value in force, or None.
        """
        target: Sizes = (threads, threads, threads) if threads else self.defaults
        if target == self.current:
            return
        pa.set_cpu_count(target[0])
        pa.set_io_thread_count(target[1])
        torch = sys.modules.get("torch")
        if torch is not None and target[2] is not None:
            torch.set_num_threads(target[2])
        self.current = target
