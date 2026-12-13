# `gocam_sd` — Relational Subgroup Discovery over Human GO-CAM Causal Activity Models

A self-contained bioinformatics spin-out investigating whether **Relational Subgroup Discovery (`Cross2` + `Cond-Agg` over 1,520 production human GO-CAM causal models)** uncovers mechanistic disease and perturbation signatures missed by GSEA and flat GO enrichment, while controlling rule-count explosion, pathway correlation, study/annotation bias, and single-cell donor confounding.

## 4-Stage Rule-Count Control Pipeline (`gocam_sd/pruning.py`)
1. **Stage 0 (NetSDM-style Feature Deduplication):** Enforces minimum support / maximum coverage bounds and collapses near-identical GO-CAM features ($\mathrm{Jaccard} \ge 0.90$) to the simpler canonical predicate.
2. **Stage 1 (Anti-Specialization Pruning):** Rejects specialized rules $A \wedge B$ (or numeric thresholds on $A$) unless they significantly improve upon parent $A$ (nested likelihood-ratio test $p < 0.01$, relative lift $\ge 1.05$, and covering $< 90\%$ of $A$).
3. **Stage 2 (Non-Redundant Selection):** Applies both **DSSD multiplicative cover + Jaccard overlap cap ($\le 0.70$, $K_{\max}=5$)** and an automatic-stopping **Bayesian MDL Rule List** (halting at 0 rules on pure noise).
4. **Stage 3 & 4 (DFD Search Correction + Model-Grouped CV + Confounder Novelty):** Validates rule pools via full-pipeline label-permutation DFD ($B=200$) and connected-component model-grouped 5-fold CV, and retains only rules surviving multivariable logistic adjustment for both **gene annotation density** ($\log(1+n_{\mathrm{GO}}), \log(1+n_{\mathrm{act}}), \log(1+n_{\mathrm{edge}})$) and **the top flat GO enrichment term**.

## Quickstart
```bash
# 1. Download public Broad GSEA, GEO bulk (PD/AD/BC), and Kang 2018 scRNA-seq cohorts
#    (Smajic et al. Brain 2022 GSE157783 midbrain snRNA-seq files go in gocam_sd/data_cache/single_cell/gse157783/)
.venv/bin/python -m gocam_sd.datasets

# 2. Run the full 32-contrast bulk + single-cell + CSD benchmark & generate REPORT.md
.venv/bin/python -m gocam_sd.run_benchmark

# 3. Generate publication figures & compile standalone write-up PDF
.venv/bin/python -m gocam_sd.plot_figures
(cd gocam_sd/paper && pdflatex gocam_sd_paper.tex && bibtex gocam_sd_paper && pdflatex gocam_sd_paper.tex && pdflatex gocam_sd_paper.tex)

# 4. Run unit tests
.venv/bin/python -m pytest -q gocam_sd/tests/test_gocam_sd.py
```
