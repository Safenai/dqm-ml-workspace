"""Fill ``tests/unit/job/key_coverage.yaml`` from a recording.

Reads the JSON lines written by ``tests.utils.record_key_paths`` and, for
each key path, lists up to ``MAX_TESTS`` tests that set it, unit tests of
the job first. Entries already in the table that are not ``missing`` are
kept, so reviewed entries and ``untestable-on-ci`` reasons survive a
refresh. Paths no test sets are ``missing``::

    python -m tests.utils.key_coverage_table key_paths.jsonl
"""

from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import yaml

from tests.utils.key_paths import schema_leaf_paths

TABLE = Path("tests/unit/job/key_coverage.yaml")
MAX_TESTS = 3
PREFERENCE = ("tests/unit/job/", "tests/unit/", "tests/e2e/")

S3_KEYS = {
    "bucket", "access_key", "secret_key", "session_token", "anonymous", "role_arn", "session_name",
    "external_id", "load_frequency", "region", "endpoint", "request_timeout", "connect_timeout",
    "scheme", "proxy_options", "tls_ca_file_path", "max_attempts", "mode", "checksum_validation",
}  # fmt: skip
"""Storage keys that only act on an S3 client."""

S3_REASON = "acts on the S3 client only; needs an S3 server, none on the CI"


def _untestable(path: str) -> dict[str, str] | None:
    if ".storage." in f".{path}" and path.rsplit(".", 1)[-1] in S3_KEYS:
        return {"untestable-on-ci": S3_REASON}
    return None


HEADER = """\
# Which test checks each configuration key (see test_key_coverage.py).
# An entry is a list of tests or `untestable-on-ci: <reason>`; `missing` (no test yet) fails test_key_coverage.py.
# Refresh from a recording with `python -m tests.utils.key_coverage_table`.
"""


def _rank(test_id: str) -> tuple[int, str]:
    for index, prefix in enumerate(PREFERENCE):
        if test_id.startswith(prefix):
            return index, test_id
    return len(PREFERENCE), test_id


def build(recording: Path, current: dict[str, Any]) -> dict[str, Any]:
    """The table: kept entries, then the recorded tests, else ``missing``."""
    tests_by_path: dict[str, set[str]] = defaultdict(set)
    for line in recording.read_text().splitlines():
        record = json.loads(line)
        if not record["test"]:
            continue
        for path in record["paths"]:
            tests_by_path[path].add(record["test"])
    table: dict[str, Any] = {}
    for path in sorted(schema_leaf_paths()):
        kept = current.get(path)
        if kept is not None and kept != "missing":
            table[path] = kept
        elif _untestable(path):
            table[path] = _untestable(path)
        elif tests_by_path.get(path):
            table[path] = sorted(tests_by_path[path], key=_rank)[:MAX_TESTS]
        else:
            table[path] = "missing"
    return table


def main(recording: str) -> None:
    """Rebuild the coverage table from a recording, keeping the entries already reviewed."""
    current = yaml.safe_load(TABLE.read_text()) if TABLE.exists() else {}
    table = build(Path(recording), current or {})
    TABLE.write_text(HEADER + yaml.safe_dump(table, sort_keys=True, width=200))
    missing = sum(1 for entry in table.values() if entry == "missing")
    print(f"{len(table)} key paths, {missing} missing")


if __name__ == "__main__":
    main(sys.argv[1])
