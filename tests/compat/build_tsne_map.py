"""Build small t-SNE maps with the installed openTSNE, for the ``tsne_compat`` nox session.

Run in an isolated environment holding one openTSNE version (no dqm-ml)::

    python tests/compat/build_tsne_map.py OUT_DIR VERSION

Writes ``OUT_DIR/opentsne-<VERSION>-<neighbors>.pkl`` for ``annoy`` and
``exact``: a 2-D map of 60 rows of width 4, pickled with ``pickle``.
"""

from pathlib import Path
import pickle
import sys

import numpy as np
import openTSNE

ROWS = 60
WIDTH = 4


def build(neighbors: str) -> object:
    """Fit a 60-row map with the given neighbor method (fixed seed, few iterations)."""
    rng = np.random.default_rng(0)
    rows = np.vstack([rng.normal(centre, 1.0, size=(ROWS // 2, WIDTH)) for centre in (0.0, 8.0)])
    affinities = openTSNE.affinity.PerplexityBasedNN(rows, perplexity=10, method=neighbors, random_state=0, n_jobs=1)
    init = openTSNE.initialization.pca(rows, random_state=0)
    embedding = openTSNE.TSNEEmbedding(init, affinities, random_state=0, n_jobs=1)
    return embedding.optimize(n_iter=50, exaggeration=12).optimize(n_iter=50)


def main(out_dir: str, version: str) -> None:
    """Write one map per neighbor method into ``out_dir``."""
    if openTSNE.__version__ != version:
        raise SystemExit(f"expected openTSNE {version}, found {openTSNE.__version__}")
    for neighbors in ("annoy", "exact"):
        path = Path(out_dir) / f"opentsne-{version}-{neighbors}.pkl"
        with path.open("wb") as handle:
            pickle.dump(build(neighbors), handle)
        print(f"wrote {path} (numpy {np.__version__})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
