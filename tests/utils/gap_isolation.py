"""Processor configs for the per-processor isolation tests.

Two ``domain_gap`` processors, each on its own vector column of the tabular
gap data (``emb_a``, ``emb_b``: disjoint pairs of visual-feature columns);
the loader splits the rows by ``source``.
"""

from typing import Any

LOADER: dict[str, Any] = {
    "name": "gap_isolation",
    "type": "parquet",
    "path": None,  # resolved to tabular_gap_data at runtime
    "batch_size": 5000,
    "split": {"by": "source", "values": ["safari", "reserve"]},
}

GAP_A: dict[str, Any] = {
    "name": "gap_a",
    "type": "domain_gap",
    "columns": {"input": ["emb_a"]},
    "distance": {"metric": "mmd_linear"},
}

GAP_B: dict[str, Any] = {
    "name": "gap_b",
    "type": "domain_gap",
    "columns": {"input": ["emb_b"]},
    "distance": {"metric": "mmd_linear"},
}
