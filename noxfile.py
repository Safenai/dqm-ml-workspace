"""Nox sessions for building, testing, linting, and documenting the dqm-ml packages."""

from pathlib import Path

from nox import Session, options, param, parametrize
from nox_uv import session

options.error_on_external_run = True
options.default_venv_backend = "uv"
options.sessions = ["lint", "spell", "test", "type_check"]

# cspell runs through npx, pinned so that local runs and CI check with the same rules.
CSPELL_VERSION = "10.7.0"


@session(
    python=["3.11", "3.12", "3.13", "3.14"],
    uv_groups=["test"],
)
def compatibility(s: Session) -> None:
    """Run core unit tests and CLI tests across Python 3.11-3.14 to verify cross-version compatibility."""
    s.env["DQM_ML_TEST_SEED"] = "42"
    s.run(
        "pytest",
        "tests/unit/core",
        *s.posargs,
    )
    s.run(
        "pytest",
        # Only quick tests for compatibility
        "tests/cli/test_job_cli.py",
        *s.posargs,
    )


@session(
    python=["3.12"],
    uv_groups=["test"],
)
def test(s: Session) -> None:
    """Run the full test suite (unit, end-to-end, CLI) with coverage.

    Reports coverage for all 6 packages and fails if it drops below 90%.
    """
    s.env["DQM_ML_TEST_SEED"] = "42"
    if not Path("examples/data/large_test_2m.parquet").exists():
        s.run("uv", "run", "python", "examples/script/generate_data.py")
    s.run(
        "pytest",
        "--cov=packages/dqm-ml-job/src",
        "--cov=packages/dqm-ml-core/src",
        "--cov=packages/dqm-ml-pytorch/src",
        "--cov=packages/dqm-ml-images/src",
        "--cov=packages/dqm-ml-encoders/src",
        "--cov=packages/dqm-ml/src",
        "--cov-report=html:docs/reports/htmlcov",
        "--cov-report=json:docs/reports/coverage.json",
        "--cov-report=term",
        "--cov-fail-under=90",
        "--html=docs/reports/pytest/pytest_report.html",
        "tests/unit",
        "tests/e2e",
        "tests/cli",
        *s.posargs,
    )


@session(
    python=["3.12"],
    uv_groups=["test"],
)
def test_custom(s: Session) -> None:
    """Run pytest with arbitrary positional arguments — passthrough for ad-hoc test execution."""
    s.env["DQM_ML_TEST_SEED"] = "42"
    s.run(
        "pytest",
        *s.posargs,
    )


@session(
    python=["3.12"],
    uv_groups=["test"],
)
def benchmark(s: Session) -> None:
    """Run performance benchmark tests from tests/benchmark."""
    s.env["DQM_ML_TEST_SEED"] = "42"
    s.run(
        "pytest",
        "tests/benchmark",
        *s.posargs,
    )


TSNE_COMPAT_VERSIONS: list[tuple[str, str, str | None]] = [
    ("1.0.0", "3.11", "numpy<2"),
    ("1.0.1", "3.12", "numpy<2"),
    ("1.0.2", "3.12", None),
    ("1.0.3", "3.12", None),
    ("1.0.4", "3.12", None),
]
"""openTSNE versions whose maps the t-SNE encoder must load: (version, Python, numpy constraint)."""


@session(
    python=["3.12"],
    uv_groups=["test"],
)
def tsne_compat(s: Session) -> None:
    """Check that t-SNE maps pickled by each openTSNE 1.0.x load in the t-SNE encoder.

    Step 1 builds, for each version of ``TSNE_COMPAT_VERSIONS``, one small map per
    neighbor method (annoy, exact) in an isolated environment holding only that
    openTSNE (``tests/compat/build_tsne_map.py``). Step 2 loads every map through
    the encoder, with the openTSNE of this session (the pinned one), and places a
    few rows (``tests/compat``). The results feed the versions table of
    ``docs/metrics/tsne.md``.

    Not part of the default sessions nor of the CI. Needs network access to install
    each openTSNE version; where a private package index is configured, run it with
    ``UV_INDEX=`` set to empty. Run it on each change of the openTSNE pin.
    """
    out_dir = s.create_tmp()
    for version, python, numpy in TSNE_COMPAT_VERSIONS:
        extra = ["--with", numpy] if numpy else []
        s.run(
            "uv", "run", "--isolated", "--no-project", "--python", python,
            "--with", f"openTSNE=={version}", *extra,
            "python", "tests/compat/build_tsne_map.py", out_dir, version,
            external=True,
        )  # fmt: skip
    s.run("pytest", "tests/compat", "-p", "no:randomly", *s.posargs, env={"DQM_ML_TSNE_COMPAT_DIR": out_dir})


@session(
    python=["3.12"],
    uv_groups=["test"],
)
def test_packaging(s: Session) -> None:
    """Run package-isolation tests (builds wheels, creates isolated venvs, runs smoke scripts)."""
    s.env["DQM_ML_TEST_SEED"] = "42"
    s.run(
        "pytest",
        "tests/packaging",
        "-m",
        "packaging",
        "--html=docs/reports/pytest/packaging_report.html",
        *s.posargs,
    )


# For some sessions, set venv_backend="none" to simply execute scripts within the existing outer
# uv-generated virtual environment, rather than have nox create a new one for each session. This
# makes commonly repeated sessions execute faster.


@session(venv_backend="none")
@parametrize(
    "command",
    [
        param(
            [
                "ruff",
                "check",
                "packages",
                "tests",
                "--select",
                "I",
                # Also remove unused imports.
                "--select",
                "F401",
                "--extend-fixable",
                "F401",
                "--fix",
            ],
            id="sort_imports",
        ),
        param(
            [
                "ruff",
                "format",
                "packages",
                "tests",
            ],
            id="format",
        ),
    ],
)
def fmt(s: Session, command: list[str]) -> None:
    """Auto-format code: (1) sort imports (I, F401), (2) format via ruff. Runs in the outer venv for speed."""
    s.run(*command)


@session(uv_groups=["lint"])
def lint(s: Session) -> None:
    """Check code quality — ruff lint + format --check on packages and tests (read-only, no fixes)."""
    s.run("ruff", "check", "packages")
    s.run("ruff", "format", "--check", "packages")
    s.run("ruff", "check", "tests")
    s.run("ruff", "format", "--check", "tests")


@session(venv_backend="none")
def lint_fix(s: Session) -> None:
    """Auto-remove unused imports (F401) in packages and tests using ruff --fix. Runs in the outer venv."""
    s.run(
        "ruff",
        "check",
        "packages",
        "tests",
        "--extend-fixable",
        "F401",
        "--fix",
    )


@session(uv_groups=["type_check"])
def type_check(s: Session) -> None:
    """Run mypy static type checking on all 6 sub-packages."""
    s.run("mypy", "packages/dqm-ml-job")
    s.run("mypy", "packages/dqm-ml-core")
    s.run("mypy", "packages/dqm-ml-images")
    s.run("mypy", "packages/dqm-ml-pytorch")
    s.run("mypy", "packages/dqm-ml-encoders")
    s.run("mypy", "packages/dqm-ml")


# Environment variable needed for mkdocstrings-python to locate source files.
doc_env = {"PYTHONPATH": "packages"}


@session(
    python=["3.12"],
    uv_groups=["docs"],
)
def docs(s: Session) -> None:
    """Build mkdocs documentation site in strict mode (warnings become errors)."""
    s.run(
        "mkdocs",
        "build",
        "--strict",
        env=doc_env,
    )


@session(
    python=["3.12"],
    uv_groups=["docs"],
)
def docs_serve(s: Session) -> None:
    """Serve mkdocs documentation locally for development preview."""
    s.run(
        "mkdocs",
        "serve",
        *s.posargs,
        env=doc_env,
    )


@session(
    python=["3.12"],
    uv_groups=["docs"],
)
def docs_offline(s: Session) -> None:
    """Build docs in non-strict mode with MKDOCS_MATERIAL_OFFLINE for offline/material distribution."""
    s.run(
        "mkdocs",
        "build",
        "--no-strict",
        env=doc_env | {"MKDOCS_MATERIAL_OFFLINE": str(True)},
    )


@session(
    python=["3.12"],
    uv_groups=["docs"],
)
def docs_gitlab_pages(s: Session) -> None:
    """Build mkdocs site into public/ directory for GitLab Pages deployment."""
    s.run(
        "mkdocs",
        "build",
        "--site-dir",
        "public",
        env=doc_env,
    )


# Install only main dependencies for the license report.
@session(
    python=["3.12"],
    uv_groups=["docs"],
)
def docs_github_pages(s: Session) -> None:
    """Deploy mkdocs site to GitHub Pages via gh-deploy."""
    s.run("mkdocs", "gh-deploy", "--force", env=doc_env)


@session(uv_groups=["licenses"], uv_no_install_project=True)
def licenses(s: Session) -> None:
    """Generate a third-party license report via pip-licenses. Installs only main dependencies."""
    s.run("pip-licenses", *s.posargs)


@session(uv_groups=["complexity"])
def complexity(s: Session) -> None:
    """Check cyclomatic complexity of source code (packages/). Fails if any function exceeds 15."""
    s.run("complexipy", "packages", "--max-complexity-allowed", "15")


@session(uv_groups=["complexity"])
def test_complexity(s: Session) -> None:
    """Check cyclomatic complexity of test code (tests/). Fails if any function exceeds 15."""
    s.run("complexipy", "tests", "--max-complexity-allowed", "15")


@session(venv_backend="none")
def spell(s: Session) -> None:
    """Spell-check the repository with cspell (Node.js), configured by cspell.json."""
    s.run("npx", "--yes", f"cspell@{CSPELL_VERSION}", "lint", ".", "--no-progress", *s.posargs, external=True)
