"""End-to-end test: full pipeline matching examples/config/full_story.yaml.

Exercises all 8 processors (visual features, ResNet-18 embeddings, completeness,
diversity, representativeness, FID, MMD-RBF, Wasserstein domain gap) on synthetic
image data with 3 sources x 2 classes = 6 selections.
"""

from pathlib import Path
from timeit import default_timer as timer

from dqm_ml_job.cli import execute
import pyarrow.parquet as pq
import pytest
from tests.utils.pipeline_configs import build_pipeline_config, make_loader, scenario_full_story

_VF_COLS = [
    "image_bytes_luminosity",
    "image_bytes_contrast",
    "image_bytes_blur",
    "image_bytes_entropy",
]
_VF_P_VALUE_COLS = [f"{c}_chi-square_p_value" for c in _VF_COLS]
_VF_GRTE_COLS = [f"{c}_grte_grte_value" for c in _VF_COLS]
_VF_KS_COLS = [f"{c}_kolmogorov-smirnov_statistic" for c in _VF_COLS]


def _assert_features_table(features_path: Path) -> None:
    """Assert the features parquet has all expected columns."""
    assert features_path.exists(), f"Missing features output: {features_path}"
    features_table = pq.read_table(features_path)
    df_features = features_table.to_pandas()

    for col in _VF_COLS:
        assert col in df_features.columns, f"Missing VF column: {col}"
    assert "image_bytes_embedding" in df_features.columns, "Missing embedding column"
    assert "source" in df_features.columns
    assert "class_name" in df_features.columns
    assert features_table.num_rows > 0, "Features output is empty"


def _assert_bounded_columns(df, columns: list[str], label: str) -> None:
    """Assert each column exists, has non-null values, and stays in [0, 1]."""
    for column in columns:
        assert column in df.columns, f"Missing {label} column: {column}"
        values = df[column].dropna()
        assert len(values) > 0, f"{column} has no non-null values"
        assert all(0.0 <= v <= 1.0 for v in values), f"{column} values outside [0, 1]"


def _assert_metrics_table(metrics_path: Path) -> None:
    """Assert the metrics parquet has all expected columns and value ranges."""
    assert metrics_path.exists(), f"Missing metrics output: {metrics_path}"
    metrics_table = pq.read_table(metrics_path)
    df_metrics = metrics_table.to_pandas()

    assert "completeness_overall" in df_metrics.columns
    overall = df_metrics["completeness_overall"].iloc[0]
    assert overall < 1.0, f"Expected completeness_overall < 1.0, got {overall}"
    assert overall > 0.8, f"Expected completeness_overall > 0.8, got {overall}"
    for col in _VF_COLS + ["quality_score"]:
        completeness_column = f"completeness_{col}"
        assert completeness_column in df_metrics.columns, f"Missing completeness column: {completeness_column}"

    for metric in ["simpson", "gini", "shannon", "richness"]:
        diversity_column = f"class_name_{metric}"
        assert diversity_column in df_metrics.columns, f"Missing diversity column: {diversity_column}"
        values = df_metrics[diversity_column].dropna()
        if len(values) > 0:
            assert values.between(0, 1).all(), f"{diversity_column} values outside [0, 1]"

    _assert_bounded_columns(df_metrics, _VF_P_VALUE_COLS, "representativeness")
    _assert_bounded_columns(df_metrics, _VF_GRTE_COLS, "GRTE")
    _assert_bounded_columns(df_metrics, _VF_KS_COLS, "KS")

    for col in _VF_COLS:
        sc = f"{col}_shannon-entropy_entropy"
        assert sc in df_metrics.columns, f"Missing shannon-entropy column: {sc}"


def _assert_gap_table(gap_path: Path) -> None:
    """Assert the gap parquet has expected columns and positive values."""
    assert gap_path.exists(), f"Missing gap output: {gap_path}"
    gap_table = pq.read_table(gap_path)
    df_gap = gap_table.to_pandas()

    assert "selection_source" in df_gap.columns
    assert "selection_target" in df_gap.columns

    # Three gap processors run in one job: delta columns carry the
    # processor-name prefix ({proc}_{metric}).
    for column in ["fid_gap_fid", "mmd_rbf_gap_mmd_rbf", "wasserstein_gap_wasserstein_1d"]:
        assert column in df_gap.columns, f"Missing gap column: {column}"
        values = df_gap[column].dropna()
        assert len(values) > 0, f"{column} has no non-null values"
        assert (values > 0).all(), f"{column} should be positive for different sources"

    assert gap_table.num_rows > 0, "Gap output is empty"


@pytest.mark.timeout(600)
def test_full_story(
    full_story_data: Path,
    output_path: Path,
) -> None:
    """Full end-to-end pipeline: features, metrics, and gap with all processors."""
    processors, base_name = scenario_full_story(str(full_story_data))

    config_path = build_pipeline_config(
        data_path=str(full_story_data),
        processors=processors,
        root_key_order=["dataloaders", "features", "metrics", "gap"],
        output_dir=str(output_path),
        config_name=base_name,
        loaders=[
            make_loader(
                data_path=str(full_story_data),
                name="safari_animals",
                batch_size=500,
                filters=[{"column": "source", "values": ["safari"]}],
                split={"by": "class_name", "values": ["elephant", "zebra"]},
            ),
            make_loader(
                data_path=str(full_story_data),
                name="reserve_animals",
                batch_size=500,
                filters=[{"column": "source", "values": ["reserve"]}],
                split={"by": "class_name", "values": ["elephant", "zebra"]},
            ),
            make_loader(
                data_path=str(full_story_data),
                name="zoo_animals",
                batch_size=500,
                filters=[{"column": "source", "values": ["zoo"]}],
                split={"by": "class_name", "values": ["elephant", "zebra"]},
            ),
        ],
    )

    start = timer()
    execute(["-p", str(config_path)])
    elapsed = timer() - start
    print(f"Execution time ({base_name}): {elapsed:.2f}s")

    features_path = output_path / f"{base_name}_features.parquet"
    metrics_path = output_path / f"{base_name}_metrics.parquet"
    gap_path = output_path / f"{base_name}_gap.parquet"

    _assert_features_table(features_path)
    _assert_metrics_table(metrics_path)
    _assert_gap_table(gap_path)

    print("All assertions passed.")
