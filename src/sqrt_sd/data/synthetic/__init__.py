"""Synthetic relational subgroup discovery benchmark generators."""

from sqrt_sd.data.synthetic.actionable import generate_actionable_vs_passenger
from sqrt_sd.data.synthetic.aggregates import (
    generate_aggregate_avg_benchmark,
    generate_aggregate_count_benchmark,
)
from sqrt_sd.data.synthetic.coreference import generate_coreference_benchmark
from sqrt_sd.data.synthetic.correlation_emm import generate_correlation_emm_benchmark
from sqrt_sd.data.synthetic.crosscutting import generate_crosscutting_zoo
from sqrt_sd.data.synthetic.multisubtype import generate_multisubtype_benchmark
from sqrt_sd.data.synthetic.perturbation import generate_perturbation_emm
from sqrt_sd.data.synthetic.robustness import generate_planted_k_benchmark

__all__ = [
    "generate_coreference_benchmark",
    "generate_crosscutting_zoo",
    "generate_actionable_vs_passenger",
    "generate_perturbation_emm",
    "generate_correlation_emm_benchmark",
    "generate_aggregate_count_benchmark",
    "generate_aggregate_avg_benchmark",
    "generate_multisubtype_benchmark",
    "generate_planted_k_benchmark",
]
