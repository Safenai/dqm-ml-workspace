"""Metric implementations for DQM ML Core.

This package contains concrete implementations of data quality metrics:
- CompletenessProcessor: Evaluates data completeness (non-null ratios)
- DistributionProcessor: Produces reference histograms on declared ranges
- RepresentativenessProcessor: Evaluates distribution representativeness
  using statistical tests (chi-square, KS, entropy, GRTE)
"""

from dqm_ml_core.metrics.completeness import CompletenessProcessor
from dqm_ml_core.metrics.distribution import DistributionProcessor
from dqm_ml_core.metrics.representativeness import RepresentativenessProcessor

__all__ = ["CompletenessProcessor", "DistributionProcessor", "RepresentativenessProcessor"]
