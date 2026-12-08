"""Pytest plugin: record the configuration keys each test sets.

Every job configuration validated during a test is reduced to its key
paths (see ``tests.utils.key_paths``) and appended, with the test id, to
the JSON lines file named by ``DQM_ML_RECORD_KEY_PATHS``. Used to fill and
refresh ``tests/unit/job/key_coverage.yaml``::

    DQM_ML_RECORD_KEY_PATHS=key_paths.jsonl pytest -p tests.utils.record_key_paths tests/unit tests/e2e

Jobs run in a subprocess are not recorded.
"""

from collections.abc import Iterator
import json
import os
from pathlib import Path
import re
from typing import Any

from dqm_ml_core.models.config import JobConfig
import pytest

from tests.utils.key_paths import config_key_paths


def current_test_id() -> str:
    """``file::[Class::]test`` of the running test, without parameters."""
    current = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
    return re.sub(r"\[.*$", "", current)


@pytest.fixture(autouse=True, scope="session")
def _record_key_paths() -> Iterator[None]:
    target = os.environ.get("DQM_ML_RECORD_KEY_PATHS")
    if not target:
        yield
        return
    original = JobConfig.model_validate.__func__  # type: ignore[attr-defined]

    def recording(cls: type[JobConfig], obj: Any, *args: Any, **kwargs: Any) -> JobConfig:
        if isinstance(obj, dict):
            line = {"test": current_test_id(), "paths": sorted(config_key_paths(obj))}
            with Path(target).open("a") as stream:
                stream.write(json.dumps(line) + "\n")
        return original(cls, obj, *args, **kwargs)  # type: ignore[no-any-return]

    JobConfig.model_validate = classmethod(recording)  # type: ignore[method-assign,assignment]
    try:
        yield
    finally:
        JobConfig.model_validate = classmethod(original)  # type: ignore[method-assign,assignment]
