# PathoTx-Bench Submission Checklist (*BMC Bioinformatics*, *bioRxiv v2.0*, and *arXiv*)

**Manuscript Title:** PathoTx-Bench: Leakage-Free, Multi-Tissue Benchmarking of Whole-Slide Image-to-Transcriptome Prediction Across Linear Baselines, Spatial Transformers, and Foundation Encoders  
**Short Running Title:** `PathoTx-Bench: Leakage-Free WSI-to-RNA Benchmark`  
**Author:** Sri Harsha Meghadri (`harsha@newgenia.com`)  
**Affiliation:** newGenia (Chrom 1 AB), Hornsbergs Strand 15F, 112 17 Stockholm, Sweden  
**ORCID:** `0000-0001-8765-5162`  
**Code Repository:** `https://github.com/harshameghadri/PathoTx-Bench`

---

## 1. Publication Package Overview (5 Main + 6 Supplementary Figures)

All figures are deterministically exported by `scripts/generate_whitepaper_figures.py` as both `300-DPI RGB PNG` (`2,250 px` double-column width) and **vector PDF** under `paper/figures/`:

### Main Figures (`Fig 1`–`Fig 5`)
1. `paper/figures/fig1_pipeline_and_cohort_audit.{png,pdf}` — Pre-analytical contamination audit (`219/1,209` mismatches, `394/1,000` biotypes, `CD68/MPDU1`) & `PathoTx-Bench` Nextflow DSL2 DAG.
2. `paper/figures/fig2_coad_benchmark_generalization.{png,pdf}` — TCGA-COAD $20\times$ 13-model raincloud leaderboard, compute Pareto & fair-loss controls, hospital-site `TSS` dumbbell + 5-fold `GroupKFold`, 3-seed stability, and fixed-$T_{\max}=200$ epoch ablation across all 6 deep models.
3. `paper/figures/fig3_cms_subtypes_and_biology.{png,pdf}` — Predicted-transcriptome CMS1–4 NTP concordance, patient-level `CMS1` vs. `CMS4` box + beeswarm contrasts, 6-domain biological validation & 23 markers, and `CAMERA-VIF` enrichment.
4. `paper/figures/fig4_spatial_attribution_and_crops.{png,pdf}` — Global bag vs. gene-specific $\text{Input} \times \text{Grad}$ focus/entropy, same-slide specificity proof (`TCGA-AZ-4615`) + immune-excluded control (`TCGA-DM-A28E`), and $20\times$ high-mag H&E patch crops with physical `2 mm` / `100 µm` scale bars.
5. `paper/figures/fig5_dinov2_multitissue_cv_and_transfer.{png,pdf}` — COAD-120 3-backbone exact-coordinate parity (`ResNet-50`, `DINOv2`, `Phikon`) + 5-fold `GroupKFold`, 5-fold outer CV in LUAD ($N=199$) & BRCA ($N=200$) with fair $2\times$-view controls, cross-modality transfer dumbbell, `TwoSlopeNorm(vcenter=0)` `Phikon − ResNet-50` deltas, and cross-tissue biology heatmap.

### Supplementary Figures (`S1 Fig`–`S6 Fig`, embedded in `paper/plos_one/S1_Appendix.pdf`)
1. `paper/figures/figS1_loss_calibration_and_forensics.{png,pdf}` — Fair-loss calibration & transcriptomics sensitivity controls.
2. `paper/figures/figS2_epoch_ablation_all6_models.{png,pdf}` — Complete $2 \times 3$ small-multiple learning curves across all 6 deep architectures (`45`, `100`, `200` budgets).
3. `paper/figures/figS3_coad_gene_concordance_and_scatters.{png,pdf}` — `Patch-GCN` vs. `RidgeCV` per-gene scatter & 6-domain predicted-vs-observed scatter diagnostics.
4. `paper/figures/figS4_global_attention_gallery.{png,pdf}` — Extended global bag attention maps with physical `2 mm` scale bars.
5. `paper/figures/figS5_gene_attribution_full_gallery.{png,pdf}` — Complete 5-slide × 3-gene $\text{Input} \times \text{Grad}$ spatial gallery.
6. `paper/figures/figS6_cms_audit_and_multitissue_distributions.{png,pdf}` — Cohort PanCanAtlas CMS cross-tabs & LUAD/BRCA 5-fold OOF backbone gain distributions.

---

## 2. *bioRxiv v2.0* & *BMC Bioinformatics* Submission Package

- **Preprint PDF (`19 pages`, inline figures):** `paper/biorxiv/PathoTx_Bench_bioRxiv_Preprint.pdf` (`paper/biorxiv/manuscript_biorxiv.tex`)
- **Double-Spaced Line-Numbered Journal Manuscript PDF (without inline images):** `paper/plos_one/PathoTx_Bench_PLOS_ONE_Manuscript.pdf` (`paper/plos_one/manuscript_plos_one.tex`)
- **Supporting Information PDF (`S1 Text`, `S1–S3 Tables`, `S1–S6 Figs`):** `paper/plos_one/S1_Appendix.pdf` (`paper/plos_one/s1_appendix.tex`)
- **Separate High-Resolution Figures for Journal Portal Upload:** Vector PDFs `paper/figures/fig1_*.pdf`–`fig5_*.pdf` (and `300-DPI PNG` mirrors)
- **BioRxiv Subject Area:** *Bioinformatics* or *Cancer Biology* (Article Type: *New Results*) | **License:** CC BY 4.0
- **arXiv Categories (`q-bio.GN` / `cs.CV`):** Upload flat source archive containing `manuscript_biorxiv.tex`, `references.bib`, `s1_appendix.tex`, and `fig*.png`/`fig*.pdf`.
- **GitHub Release & Zenodo DOI:** Tag `v2.0.0` on `https://github.com/harshameghadri/PathoTx-Bench` so Zenodo mints a permanent archival DOI for **Data and Code Availability**.
