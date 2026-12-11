"""SQRT model components: sparse attention, relational encoder, subgroup losses, and rule extraction."""

from sqrt_sd.models.losses import (
    attention_entropy_loss,
    cost_sparsity_loss,
    description_diversity_loss,
    nuisance_conditioned_loss,
    perturbation_emm_loss,
    set_wracc_loss,
    slot_diversity_loss,
    wracc_loss,
)
from sqrt_sd.models.rule_extraction import (
    ExtractedRule,
    RelationalClause,
    evaluate_relational_clause,
    extract_subgroup_rules,
)
from sqrt_sd.models.sparse_attn import entmax15, masked_sparse_normalize, sparsemax
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel, SQRTOutput

__all__ = [
    "SQRTConfig",
    "SQRTModel",
    "SQRTOutput",
    "ExtractedRule",
    "RelationalClause",
    "evaluate_relational_clause",
    "extract_subgroup_rules",
    "sparsemax",
    "entmax15",
    "masked_sparse_normalize",
    "wracc_loss",
    "set_wracc_loss",
    "description_diversity_loss",
    "nuisance_conditioned_loss",
    "perturbation_emm_loss",
    "cost_sparsity_loss",
    "attention_entropy_loss",
    "slot_diversity_loss",
]
