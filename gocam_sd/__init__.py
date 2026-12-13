"""Self-contained Relational Subgroup Discovery over Human GO-CAM Causal Activity Models.

Provides:
  - 3-table leak-free GO-CAM relational schema (`genes -> gocam_activities -> gocam_causal_edges`)
  - 4-stage rule-count control & compression pipeline:
      Stage 0: NetSDM-style feature deduplication (Jaccard >= 0.90) + support/tautology bounds
      Stage 1: Anti-specialization pruning (nested LRT + Fisher vs. simpler parent rule)
      Stage 2: Non-redundant selection (DSSD cover + Jaccard cap, and Bayesian MDL RuleList)
      Stage 3: Search-corrected DFD label permutation (B=200) + model-grouped 5-fold CV
      Stage 4: Study-bias (annotation density) & top-flat-GO multivariable confounder adjustment
  - Multi-cohort public bulk (Broad GSEA + NCBI GEO PD/AD/BC) and donor-aware single-cell
    (Kang 2018 PBMC IFN-beta & Smajic 2022 Midbrain PD) loaders with paired pseudobulk DE.
"""

__all__ = ["schema", "pruning", "baselines", "datasets"]
