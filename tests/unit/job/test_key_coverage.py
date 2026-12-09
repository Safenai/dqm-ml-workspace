"""Every configuration key is tested.

``key_coverage.yaml`` maps each key path the job configuration accepts
(see ``tests.utils.key_paths``) to the tests that check its effect, or
says why it cannot be tested on the CI. These tests keep the table in step
with the configuration and with the test suite.
"""

import ast
from functools import cache
from pathlib import Path
from typing import Any

from tests.utils.key_paths import schema_leaf_paths
import yaml

TABLE = Path(__file__).with_name("key_coverage.yaml")

MISSING = "missing"
UNTESTABLE = "untestable-on-ci"


def _table() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(TABLE.read_text())
    return loaded


@cache
def _test_names(test_file: str) -> set[str]:
    """``test`` and ``Class::test`` names defined in a test file."""
    tree = ast.parse(Path(test_file).read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names |= {f"{node.name}::{f.name}" for f in node.body if isinstance(f, ast.FunctionDef)}
    return names


def test_every_key_has_an_entry() -> None:
    """Each accepted key path is in the table, and the table names no other path."""
    table = set(_table())
    schema = schema_leaf_paths()

    assert sorted(schema - table) == [], "keys without an entry in key_coverage.yaml"
    assert sorted(table - schema) == [], "entries for keys the configuration does not accept"


def test_entries_are_well_formed() -> None:
    """An entry is a list of tests or ``untestable-on-ci`` with a reason; ``missing`` is refused."""
    for path, entry in _table().items():
        assert entry != MISSING, f"{path}: no test checks this key"
        if isinstance(entry, dict):
            assert list(entry) == [UNTESTABLE], path
            assert entry[UNTESTABLE], f"{path}: give the reason it cannot be tested on the CI"
        else:
            assert isinstance(entry, list), path
            assert entry, path


def test_named_tests_exist() -> None:
    """Each test named in the table exists."""
    unknown = []
    for path, entry in _table().items():
        for test_id in entry if isinstance(entry, list) else []:
            test_file, _, name = test_id.partition("::")
            if not Path(test_file).is_file() or name not in _test_names(test_file):
                unknown.append(f"{path}: {test_id}")
    assert unknown == []
