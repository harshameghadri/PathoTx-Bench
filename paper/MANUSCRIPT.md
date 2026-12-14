# PathoTx-Bench: Leakage-Free, Multi-Tissue Benchmarking of Whole-Slide Image-to-Transcriptome Prediction Across Linear Baselines, Spatial Transformers, and Foundation Encoders

**Short Title:** PathoTx-Bench: Leakage-Free WSI-to-RNA Benchmark  
**Author:** Sri Harsha Meghadri<sup>1,\*</sup>  
<sup>1</sup>newGenia (Chrom 1 AB), Hornsbergs Strand 15F, 112 17 Stockholm, Sweden  
<sup>\*</sup>Corresponding author: `harsha@newgenia.com` | ORCID: `0000-0001-8765-5162`  
**Repository:** [https://github.com/harshameghadri/PathoTx-Bench](https://github.com/harshameghadri/PathoTx-Bench)

---

## Abstract

Routine hematoxylin and eosin (H&E) whole-slide images (WSIs) capture tissue morphology at clinical scale, whereas bulk RNA-sequencing (RNA-seq) remains costly for routine deployment. Although deep learning and pathology foundation encoders increasingly target WSI-to-transcriptome prediction, fair comparisons are frequently confounded by tissue-state pairing mismatches, non-coding transcript contamination, data leakage, untuned linear baselines, and domain shifts between frozen and formalin-fixed paraffin-embedded (FFPE) slides. We present **PathoTx-Bench**, an open-source, patient-disjoint evaluation suite and Nextflow DSL2 pipeline benchmarking 13 linear, multiple-instance learning (MIL), graph, and spatial transformer architectures across 857 patients (1,656 matched 20× WSI bags) from The Cancer Genome Atlas colon adenocarcinoma (COAD), lung adenocarcinoma (LUAD), and breast invasive carcinoma (BRCA) cohorts. Auditing raw COAD pairings excluded 219 of 1,209 (18.1%) normal-versus-tumor mismatches and 394 of 1,000 (39.4%) non-coding variance entries. On held-out COAD primary tumors ($N = 70$, 0.50 µm/px), Patch-GCN ($r = 0.3747$, 778/1,000 false discovery rate [FDR] $q < 0.05$ genes), Cross-Modal ($r = 0.3684$), and Edge-Aware ($r = 0.3641$, 777/1,000 FDR genes) outperformed validation-tuned RidgeCV ($r = 0.3086$, 656/1,000) across contributing hospitals and 5-fold site-disjoint GroupKFold ($r = 0.3206$ vs. $0.3029$). Early stopping prevented unstopped 200-epoch deep models from overfitting below RidgeCV. Predicted transcriptomes stratified Consensus Molecular Subtypes (NTP balanced accuracy $62.9\%$ vs. $50.7\%$), validated six biological domains led by desmoplastic stroma ($r = 0.6397$, $q = 1.25 \times 10^{-9}$), and localized gene-specific $\text{Input} \times \text{Grad}$ attribution up to 88.1-fold. Across 5-fold outer CV in LUAD ($N = 199$) and BRCA ($N = 200$), a non-pathology Vision Transformer control (`DINOv2-base`, 0 TCGA slides) matched pathology-pretrained `Phikon` on frozen tissue with spatial transformers (`0.2509` vs. `0.2387` in LUAD; `0.3244` vs. `0.3123` in BRCA), whereas Phikon excelled on linear readouts, FFPE slides, and cross-preservation transfer; paired 50/50 Frozen-plus-FFPE ensembles reached $r = 0.2912$ (LUAD) and $0.3550$ (BRCA), outperforming same-modality 2-seed ensembles.

---

## Introduction

Predicting continuous bulk RNA-sequencing (RNA-seq) gene expression profiles directly from diagnostic hematoxylin and eosin (H&E) whole-slide images (WSIs) offers a scalable route toward virtual molecular profiling in precision oncology [1,3]. Whereas bulk transcriptomics captures pathway activation and molecular subtypes across colorectal, lung, and breast carcinomas [15–18], routine sequencing remains constrained by tissue consumption, turnaround latency, and assay cost. By contrast, archival H&E slides preserve cellular morphology and tumor–microenvironment organization at sub-micron resolution across virtually every surgical pathology specimen. Demonstrating that histological morphology encodes quantitative transcriptomic variation—from lymphocytic infiltration and stromal desmoplasia to proliferative tumor fronts—could enable low-cost screening for molecular biomarkers and tumor microenvironment states [1,3].

Methodological development for WSI-to-transcriptome prediction has progressed rapidly from tile-level convolutional encoders with multi-instance pooling to spatially structured graphs, hierarchical transformers, and self-supervised pathology foundation models. Early bulk-prediction frameworks such as HE2RNA paired ImageNet-pretrained ResNet-50 features with k-means supertile aggregation and multilayer perceptrons [1], building on gated attention multiple-instance learning (MIL) [10]. Subsequent architectures incorporated spatial graphs (Patch-GCN) [22], multi-scale hierarchical attention (M2OST) [11], linearized attention transformers (SEQUOIA) [3], and large-scale self-supervised Vision Transformer (ViT) encoders pretrained directly on pan-cancer histopathology tiles, including Phikon [8] and UNI [9]. Multimodal extensions such as Path2Omics have further examined joint learning across frozen and formalin-fixed paraffin-embedded (FFPE) preparations [12].

Despite these architectural advances, four recurring methodological confounders complicate interpretation across published benchmarks. First, systematic evaluations in single-cell perturbation modeling [5] and spatial transcriptomics prediction [4] demonstrated that complex deep neural networks frequently fail to surpass deliberately simple, properly regularized linear baselines, particularly under fair validation budgets or fixed optimization schedules. Second, multi-institutional pathology repositories harbor pervasive pre-analytical and hospital-site confounders: Tissue Source Site (TSS) signatures inflate accuracy under non-site-disjoint cross-validation [2], TCGA bulk RNA-seq derives from fresh-frozen tissue whereas diagnostic WSIs are predominantly FFPE [1], and pathology foundation models pretrained on TCGA slides carry unlabeled visual exposure to benchmark cohorts [6], making non-pathology ViT controls (such as DINOv2 [26]) essential to separate ViT architecture gains from TCGA domain pretraining. Third, indiscriminate gene-set averaging masks unexpressed or non-coding variance noise [4] and inter-gene correlation (requiring correlation-adjusted CAMERA-VIF enrichment [27]). Fourth, combining paired Frozen and FFPE slides doubles input tissue views relative to single-modality models unless benchmarked against fair same-modality 2-seed ensembles.

To address these gaps without architectural bias, we developed **PathoTx-Bench**, an open-source, tissue-agnostic benchmarking suite, 13-subcommand CLI (`pathotx`), and Nextflow DSL2 workflow [20] enforcing patient-disjoint splitting, training-only patch standardization, and one-sided inferential statistics. Evaluating 857 unique patients (1,656 matched 20× WSI bags) across TCGA-COAD, TCGA-LUAD, and TCGA-BRCA, we answer five empirical questions: (1) how strongly pre-analytical tissue-state mismatches and non-coding STAR variance entries distort cohort targets; (2) whether spatial MIL and transformer models outperform validation-tuned linear baselines across contributing hospitals, site-disjoint folds, multi-seed runs, and fixed-$T_{\max}=200$ early-stopping budgets; (3) whether predicted expression stratifies COAD Consensus Molecular Subtypes ($\text{CMS1}$–$\text{CMS4}$) [15], passes correlation-adjusted CAMERA-VIF enrichment, and localizes histological compartments via gene-specific $\text{Input} \times \text{Grad}$ attribution with 20× H&E patch inspection; (4) how much of Phikon's advantage over ResNet-50 reflects modern ViT representation quality versus TCGA pathology pretraining when benchmarked against non-pathology `DINOv2-base` across COAD-120 and 5-fold outer CV in LUAD and BRCA; and (5) whether paired 50/50 Frozen-plus-FFPE ensembles outperform fair same-modality 2-seed ensembles.

---

## Implementation

PathoTx-Bench is implemented in Python (PyTorch, scikit-learn, SciPy, OpenSlide, h5py) as a modular 13-subcommand CLI (`pathotx`) coupled to an 11-process Nextflow DSL2 pipeline (`workflows/pathotx_bench.nf`, Nextflow $\ge 23.10.0$) supporting local, synthetic CI `test`, Docker, Singularity/Apptainer, and SLURM execution profiles (Fig 1D). Five tissue-tailored YAML quality-control presets standardize WSI tiling to physical $0.50\ \mu\text{m}/\text{px}$ ($20\times$ equivalent) while enforcing three zero-leakage gates: (i) `TCGA-XX-XXXX` patient- and TSS-disjoint splitting, (ii) double-precision (`float64`) patch-level feature standardization computed strictly on training bags, and (iii) an $80,000$-pixel intra-slide coordinate isolation boundary across multi-slide patient bags. Full CLI specifications, YAML presets, and container directives are documented in the repository (`https://github.com/harshameghadri/PathoTx-Bench`).

---

## Materials and Methods

### Study Design, Cohorts, and Pre-Analytical Quality-Control Auditing

All analyses were conducted retrospectively on de-identified whole-slide images, GENCODE v36 augmented STAR RNA-seq counts, and clinical metadata from TCGA-COAD, TCGA-LUAD, and TCGA-BRCA accessed via the NCI Genomic Data Commons (GDC) [16–18]. To eliminate patient-level leakage, all slides belonging to a 12-character submitter ID (`TCGA-XX-XXXX`) were assigned exclusively to a single train, validation, or held-out test split (70%/15%/15%, seed 42), supplemented by 5-fold site-disjoint `GroupKFold` grouped by the two-character TCGA Tissue Source Site (TSS) hospital code [2].

Three cancer cohorts totaling 857 aligned patients and 1,656 matched 20× WSI bags were curated under a strict biospecimen contract (`sample_type_wsi == sample_type_rna`), with held-out test sets restricted exclusively to Primary Tumor specimens (Fig 1A, 1C). In TCGA-COAD ($N = 458$ patients, 858 matched bags across 25 TSS hospitals; 320 train / 68 validation / 70 test), auditing 1,209 candidate patient-level pairings constructed without sample-type verification uncovered 219 mismatches (18.1%) combining Solid Tissue Normal slides with Primary Tumor RNA or vice versa; enforcing sample-type parity removed all cross-state contamination. Across the 858 COAD bags, preparations comprised 385 frozen tissue sections (TS, 44.87%), 459 biobank frozen sections (BS, 53.50%), and 14 frozen middle sections (MS, 1.63%), originally scanned at $40\times$ ($n = 472$), $20\times$ ($n = 383$), and $5\times$ ($n = 3$; median $0.252\ \mu\text{m}/\text{px}$). For cross-preservation benchmarking, paired primary-tumor cohorts with both fresh-frozen (`TS`/`BS`) and diagnostic FFPE (`DX`) slides were curated for TCGA-LUAD ($N = 199$ aligned patients across 28 TSS; 398 bags) and TCGA-BRCA ($N = 200$ aligned patients across 25 TSS; 400 bags), evaluated under full 5-fold patient-disjoint outer cross-validation. An exact-coordinate 3-backbone parity sub-cohort of 120 TCGA-COAD primary-tumor patients (84 train / 18 validation / 18 test; 23,037 identical patches) was additionally evaluated.

STAR-count tables (60,660 rows after stripping `N_unmapped`, `N_multimapping`, `N_noFeature`, and `N_ambiguous`) were transformed via $y = \log_2(\text{TPM}_{\text{unstranded}} + 1)$ and restricted to GENCODE v36 `protein_coding` genes plus `IGKC` (19,963 candidate transcripts; Fig 1B). For each split/fold, the top $G = 1,000$ highest-variance transcripts were selected strictly on training patients and augmented with missing pre-specified biological panel markers (65 total curated markers in COAD, LUAD, and BRCA).

### Tile Extraction, Encoders, and Model Benchmarking

Whole-slide images were decoded via OpenSlide [21] and tiled into $512 \times 512$-pixel patches standardized to $0.50\ \mu\text{m}/\text{px}$ ($20\times$). Patches were encoded using frozen weights from three backbones: ImageNet-1k ResNet-50 (2,048D), non-pathology self-supervised ViT-B/14 `facebook/dinov2-base` (768D, pretrained on 142M natural images with zero pathology/TCGA exposure) [26], and pathology self-supervised ViT-B/16 `owkin/phikon` (768D, pretrained via iBOT on $>40$M pan-cancer TCGA tiles with zero RNA targets) [8]. Standardization used training-split `float64` patch statistics, with stochastic sampling ($N_{\max}=512$ patches) during training and deterministic evenly spaced sampling at evaluation.

Thirteen models were benchmarked on COAD ($N = 458$): seven linear/tree baselines (`MeanPredictor`, fixed Ridge $\alpha=1.0$ and $\alpha=10.0$, 25-alpha GCV `RidgeCV`, `ElasticNet`, validation-tuned `ElasticNet`, and 100-tree `RandomForest`) and six deep architectures (`Gated Attention MIL` [10], `Patch-GCN` $k=8$ spatial graph [22], `LoRA Foundation Adapter`, `M2OST` [11], `Cross-Modal PathGen`, and `Edge-Aware Spatial Transformer`). Deep models trained with AdamW ($\text{lr}=3\times 10^{-4}$, weight decay $10^{-3}$) under `HybridMSEPearsonLoss` ($\lambda_{\text{MSE}}=0.25, \lambda_{\text{corr}}=0.75$) and fair-loss `MSELoss` controls, evaluated across 3 random seeds (42, 123, 456) and a fixed cosine schedule ($T_{\max}=200$) across 45-, 100-, and 200-epoch budgets.

### Statistical, Subtype, and Spatial Validation

Gene-level predictability used one-sided Pearson $r$ and Spearman $\rho$ (`alternative="greater"`), assigning $r = 0.0$ ($p = 1.0$) to constant predictions and controlling multiplicity across $G = 1,000$ genes via Benjamini–Hochberg FDR ($q < 0.05$) [19]. Paired backbone, modality, and model comparisons used patient-level bootstrap 95% CIs, patient-swap permutation tests, and two-sided paired Wilcoxon tests across genes. Six pre-specified biological domains (Immune Infiltration, Tumor Proliferation, Desmoplastic Stroma, Angiogenesis/Vasculature, Apoptosis/Cell Death, Immune Checkpoints) were tested via patient-level composite z-scores with 6-domain BH-FDR ($q < 0.05$) and correlation-adjusted CAMERA-VIF gene-set enrichment [27]. TCGA-COAD Consensus Molecular Subtypes ($\text{CMS1}$–$\text{CMS4}$) were called via Nearest Template Prediction [17,18] on observed RNA and evaluated for out-of-sample predicted-transcriptome NTP concordance and $\text{CMS1}$ vs. $\text{CMS4}$ immune/stromal separation. Gene-specific spatial attribution used $|\nabla_{h_k}\hat{y}_g \odot h_k|$ ($\text{Input} \times \text{Grad}$), verified with physical scale bars and $20\times$ H&E patch crops (`openslide.read_region`).

---

## Results

### Pre-Analytical Quality-Control Auditing Prevents Tissue and Biotype Contamination

Auditing raw TCGA-COAD pairings uncovered two major contamination sources (Fig 1A–1B). First, barcode-only pairing yielded 1,209 candidate pairs containing 219 (18.1%) tissue-state mismatches (128 Solid Tissue Normal slides paired to Primary Tumor RNA, 86 Primary Tumor slides paired to Normal RNA, and 5 mixed pairs); enforcing `sample_type_wsi == sample_type_rna` isolated 990 matched pairs and $N = 458$ COAD patients (858 standardized 20× bags; Fig 1C). Second, ranking STAR counts without biotype filtering filled 394 of the top 1,000 targets (39.4%) with non-coding transcripts (113 processed pseudogenes, 108 `IG_V_gene` segments, 52 lncRNAs, 17 miRNAs, and 104 other entries), displacing 17 of 19 core biological markers. Biotype filtering retained 19,963 coding (+`IGKC`) candidates across COAD, LUAD, and BRCA (Fig 1B–1C) within the reproducible `pathotx` Nextflow DSL2 workflow (Fig 1D).

![Fig 1. Pre-analytical contamination audit, multi-cohort biospecimen summary, and PathoTx-Bench Nextflow DSL2 architecture.](figures/fig1_pipeline_and_cohort_audit.png)

### Spatial MIL Architectures Outperform Tuned Linear Baselines Across Hospitals When Protected by Early Stopping

On held-out TCGA-COAD primary tumors ($N = 70$, ResNet-50 20×, 1,000 genes), validation-tuned `RidgeCV` established a strong linear anchor at median $r = 0.3086$ ($\rho = 0.3099$, 656/1,000 Pearson FDR $q < 0.05$ genes, MSE $= 2.1682$ in $1.2\text{ s}$), far above untuned Ridge $\alpha = 1.0$ ($r = 0.2373$) and $\alpha = 10.0$ ($r = 0.2453$) as well as `ElasticNet` ($0.2776$), tuned `ElasticNet` ($0.2841$), and `Random Forest` ($0.2899$, $440.9\text{ s}$; Table 1; Fig 2A–2B). All six early-stopped deep architectures outperformed `RidgeCV`: `Patch-GCN` ranked first ($r = 0.3747$, 778 FDR genes), followed closely by `Cross-Modal` ($r = 0.3684$, 763 FDR, $29.0\text{ s}$), `Edge-Aware` ($r = 0.3641$, 777 FDR; paired patient-swap vs. `RidgeCV` $\Delta = +0.0555$, $95\%$ CI $[0.0131, 0.0836]$, $p = 0.0320$), `M2OST` ($r = 0.3491$, 742 FDR), `Gated MIL` ($r = 0.3297$, 690 FDR), and `LoRA Adapter` ($r = 0.3265$, 703 FDR). Fair-loss controls confirmed that `MSELoss` with `val_r` checkpointing (`Edge-Aware` $r = 0.3742$) matched `HybridMSEPearsonLoss`, whereas `Mean-Pool MLP (Hybrid)` ($r = 0.3442$) trailed spatial graph/transformer models (Fig 2B; Fig S1).

Across the seven contributing hospitals with $n \ge 5$ test patients, `Edge-Aware` and `Patch-GCN` each beat `RidgeCV` in 6 of 7 centers (including `D5` $0.3663$ / $0.4650$ vs. $0.1772$ and `F4` $0.2670$ / $0.3167$ vs. $0.1745$), and under strict 5-fold unseen-hospital `GroupKFold` across all 25 hospitals, `Edge-Aware` ($r = 0.3206$) and `Patch-GCN` ($0.3104$) maintained consistent gains over `RidgeCV` ($0.3029$) and `Mean-Pool Linear` ($0.2686$; Fig 2C). Across three random seeds (42, 123, 456), `Edge-Aware` averaged $r = 0.3831 \pm 0.0070$ and `Patch-GCN` $0.3718 \pm 0.0062$ (Fig 2D). Under a fixed cosine schedule ($T_{\max}=200$), validation performance peaked early (epochs 7–29 for most models; Fig 2E; Fig S2); training to epoch 200 without early stopping caused `LoRA` ($0.2958$), `Gated MIL` ($0.3073$), and `M2OST` ($0.3141$) to fall to or below `RidgeCV` ($0.3086$).

**Table 1. Held-out TCGA-COAD 20× test performance across all 13 benchmarked architectures ($N = 70$ test patients, ResNet-50 2,048D, 1,000 genes).**

| Model | Regime | Med. $r$ | Med. $\rho$ | Mean MSE | Pearson FDR ($q<0.05$) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Patch-GCN Microenv. Graph** | Spatial Graph | **0.3747** | **0.3682** | 2.2074 | **778** | 218.4 |
| Cross-Modal PathGen Transformer | Cross-Attn. | 0.3684 | 0.3632 | 2.2298 | 763 | 29.0 |
| Edge-Aware Spatial Transformer | Spatial Transf. | 0.3641 | 0.3581 | 2.2161 | 777 | 213.8 |
| M2OST Spatial Transformer | Hier. Transf. | 0.3491 | 0.3359 | 2.2395 | 742 | 90.3 |
| Gated Attention MIL | Deep MIL | 0.3297 | 0.3198 | 2.2387 | 690 | 40.6 |
| LoRA Foundation Adapter | Bottleneck | 0.3265 | 0.3195 | 2.2729 | 703 | 40.0 |
| **Tuned RidgeCV (25-Alpha GCV)** | Linear | **0.3086** | **0.3099** | **2.1682** | **656** | 1.2 |
| Random Forest (100 trees) | Tree Ensemble | 0.2899 | 0.2755 | 2.2422 | 607 | 440.9 |
| Tuned ElasticNet (Val Grid) | Linear | 0.2841 | 0.2877 | 2.2121 | 600 | 74.6 |
| ElasticNet ($\alpha=0.1, \ell_1=0.5$) | Linear | 0.2776 | 0.2860 | 2.4137 | 593 | 6.1 |
| Strong Ridge ($\alpha=10.0$) | Linear | 0.2453 | 0.2462 | 3.4477 | 523 | 0.7 |
| Ridge Regression ($\alpha=1.0$) | Linear | 0.2373 | 0.2376 | 3.6332 | 507 | 0.7 |
| Mean Predictor Baseline | Empirical | 0.0000 | 0.0000 | 2.4806 | 0 | 0.1 |

![Fig 2. TCGA-COAD 20x 13-model leaderboard, compute Pareto, hospital generalization, multi-seed stability, and fixed-Tmax epoch ablation.](figures/fig2_coad_benchmark_generalization.png)

### Predicted Transcriptomes Recapitulate Colorectal Subtypes and Six Biological Domains

NTP stratification of the 458 COAD patients identified 85 $\text{CMS1}$ (18.6%, 73.8% MSI-H), 159 $\text{CMS2}$ (34.7%, 89.0% CIN), 76 $\text{CMS3}$ (16.6%), 127 $\text{CMS4}$ (27.7%), and 11 Unclassified (2.4%) cases (Fig S6A). Running NTP directly on out-of-sample predicted test transcriptomes ($N = 70$) yielded higher subtype concordance for spatial models (`Patch-GCN` 59.4% overall / **62.9% balanced accuracy**; `Edge-Aware` 59.4% / 61.6%) than `RidgeCV` (49.3% / 50.7%; Fig 3A). On held-out `CMS1` ($n = 13$) versus `CMS4` ($n = 23$) patient contrasts, spatial predictions significantly separated both immune (`Patch-GCN` median $1.251$ vs. $0.073$, $p = 0.0074$; `Edge-Aware` $p = 0.0326$; `RidgeCV` $p = 0.0649$ ns) and stromal (`Edge-Aware` $p = 0.0190$; `Patch-GCN` $p = 0.0434$) composite scores (Fig 3B).

All six biological domains were validated under 6-domain BH-FDR ($q < 0.05$) in COAD 20× (`Patch-GCN` composites: Desmoplastic Stroma $r = 0.6397, q = 1.25 \times 10^{-9}$, 4/4 genes; Immune Infiltration $r = 0.6049, q = 1.46 \times 10^{-8}$, 6/7 genes; Angiogenesis $r = 0.6007, q = 1.93 \times 10^{-8}$, 3/3; Immune Checkpoints $r = 0.5944, q = 2.90 \times 10^{-8}$, 3/3; Proliferation $r = 0.2947, q = 6.63 \times 10^{-3}$, 2/3; Apoptosis $r = 0.2742, q = 1.08 \times 10^{-2}$, 1/3; Fig 3C; Fig S3). Forensics confirmed that *CD68* nullity traces to sense-strand overlap with *MPDU1* at `chr17p13.1` in unstranded STAR counts (`26.4%` zeros vs. `0.7%` stranded). Correlation-adjusted CAMERA-VIF enrichment ($\text{VIF} = 1.1\text{--}6.0$) confirmed positive mean correlation gains for EMT and Stroma sets while appropriately tempering inflated unadjusted $p$-values (Fig 3D).

![Fig 3. Predicted-transcriptome CMS1-4 stratification, patient-level signature contrasts, 6-domain biology, and CAMERA-VIF enrichment.](figures/fig3_cms_subtypes_and_biology.png)

### Gene-Specific $\text{Input} \times \text{Grad}$ Localizes Histological Niches Obscured by Global Bag Pooling

Across 20 global bag attention maps (5 slides $\times$ 4 models) versus 15 gene-specific $\text{Input} \times \text{Grad}$ maps, gene-specific attribution sharpened focus ratios from broad global pooling (`Edge-Aware` $1.4\times\text{--}1.8\times$, entropy $6.0\text{--}6.9$) up to $88.1\times$ (entropy $3.78$; Fig 4A; Figs S4–S5). On the same immune-infiltrated slide (`TCGA-AZ-4615`), `CD8A` $\text{Input} \times \text{Grad}$ ($88.1\times$) and `COL1A1` $\text{Input} \times \text{Grad}$ ($48.8\times$) highlighted distinct lymphocytic versus stromal regions, while immune-excluded `TCGA-DM-A28E` showed low predicted `CD8A` ($0.59$ vs. true $0.37$; Fig 4B). Pairing WSI overlays with native `20×` H&E patch crops (`100 µm` scale bars) directly verified TIL aggregates (`AZ-4615` `CD8A`), fibrotic stroma (`AZ-6607` `COL1A1`, $33.6\times$), and hypercellular tumor nests (`A6-6648` `MKI67`, $19.2\times$; Fig 4C).

![Fig 4. Spatial focus benchmark, same-slide gene specificity, and 20x H&E patch crops with physical scale bars.](figures/fig4_spatial_attribution_and_crops.png)

### DINOv2 Control, 5-Fold LUAD/BRCA CV, and Paired Frozen-Plus-FFPE Ensembles

In the COAD-120 3-backbone parity cohort (`23,037` identical patches; Fig 5A), both ViTs substantially beat ResNet-50 (`RidgeCV` $0.1862$): in-distribution `Phikon` led linear/MIL (`RidgeCV` $0.2381$, `Gated MIL` $0.2314$) while non-pathology `DINOv2` led `LoRA` ($0.2222$, 88 FDR genes), and under 5-fold unseen-hospital `GroupKFold` (`Edge-Aware`), `DINOv2` ($0.2096 \pm 0.0282$) and `Phikon` ($0.1998 \pm 0.0366$) clearly outperformed `ResNet-50` ($0.1311 \pm 0.0231$).

Across full 5-fold outer CV in LUAD ($N = 199$, 857 genes) and BRCA ($N = 200$, 866 genes; Table 2; Fig 5B, 5D; Fig S6B), two distinct regimes emerged. With a deep spatial transformer (`Edge-Aware`), non-pathology `DINOv2` matched or slightly exceeded `Phikon` on fresh-frozen slides (`0.2509` vs. `0.2387` in LUAD; `0.3244` vs. `0.3123` in BRCA; swap $p > 0.37$), proving that ViT architecture—not TCGA pretraining leakage—drives most of the frozen-tissue gain over `ResNet-50` (`0.1850` and `0.2524`, $p \le 0.001$). Conversely, pathology-pretrained `Phikon` significantly outperformed `DINOv2` on direct linear readouts (`RidgeCV` LUAD FFPE $0.2044$ vs. $0.1445$, BRCA Frozen $0.2987$ vs. $0.2401$, BRCA FFPE $0.2486$ vs. $0.1767$; all $p = 0.0005$) and led FFPE deep models (`LUAD FFPE Edge-Aware` $0.2433$; `BRCA FFPE Patch-GCN` $0.2748$). Under fair $2\times$-view controls (`Edge-Aware`, Phikon), `50/50` Frozen-plus-FFPE prediction averaging reached OOF $r = 0.2912$ (753 FDR genes) in LUAD and $r = 0.3550$ (758 FDR genes) in BRCA, significantly beating same-modality 2-seed ensembles (`frozen_2seed`: $0.2598$, $p = 0.0030$ in LUAD; $0.3298$, $p = 0.0285$ in BRCA; Fig 5B). Cross-modality transfer (`Frozen->FFPE` / `FFPE->Frozen`) collapsed under `ResNet-50` (`BRCA Frozen->FFPE` $r = 0.0072$ zero-shot) but was stabilized by `Phikon` and `DINOv2` with target normalization (up to $r = 0.2227$ for `BRCA FFPE->Frozen Phikon Edge-Aware`; Fig 5C). Consistent cross-tissue biological testing across all 13 `Edge-Aware` arms confirmed Stroma, Immune, and Checkpoints generalize across COAD, LUAD, and BRCA (Fig 5D).

**Table 2. Five-fold outer CV OOF median Pearson $r$ (BH-FDR $q<0.05$ genes) across 3 backbones and fair $2\times$-view controls in LUAD ($N = 199$, 857 genes) and BRCA ($N = 200$, 866 genes).**

| Cohort & Modality | Backbone | RidgeCV | Gated MIL | Patch-GCN | Edge-Aware | 2-Seed Same-Mod. (`EA`) | 50/50 Frz+FFPE (`EA`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LUAD Frozen | ResNet-50 | 0.1539 (455) | 0.1820 (580) | 0.0214 (90) | 0.1850 (588) | 0.2050 (632) | 0.2430 (712) |
| LUAD Frozen | DINOv2 (0 TCGA) | 0.2168 (575) | **0.2496** (706) | 0.1067 (327) | **0.2509** (693) | **0.2686** (727) | 0.2893 (758) |
| LUAD Frozen | Phikon (TCGA SSL) | **0.2280** (578) | 0.2458 (687) | **0.1440** (444) | 0.2387 (691) | 0.2598 (717) | **0.2912** (753) |
| LUAD FFPE | ResNet-50 | 0.1110 (379) | 0.1734 (535) | 0.0439 (149) | 0.1955 (630) | 0.2033 (656) | — |
| LUAD FFPE | DINOv2 (0 TCGA) | 0.1445 (439) | **0.2252** (666) | 0.0936 (296) | 0.2332 (690) | 0.2453 (726) | — |
| LUAD FFPE | Phikon (TCGA SSL) | **0.2044** (562) | 0.2170 (676) | **0.1664** (518) | **0.2433** (721) | **0.2523** (734) | — |
| BRCA Frozen | ResNet-50 | 0.1790 (492) | 0.2080 (582) | 0.2118 (635) | 0.2524 (698) | 0.2479 (697) | 0.2600 (686) |
| BRCA Frozen | DINOv2 (0 TCGA) | 0.2401 (592) | 0.2760 (680) | **0.2954** (735) | **0.3244** (740) | **0.3449** (752) | 0.3535 (760) |
| BRCA Frozen | Phikon (TCGA SSL) | **0.2987** (659) | **0.2933** (725) | 0.2584 (694) | 0.3123 (750) | 0.3298 (765) | **0.3550** (758) |
| BRCA FFPE | ResNet-50 | 0.0930 (360) | 0.1540 (470) | 0.0544 (93) | 0.1612 (486) | 0.1769 (534) | — |
| BRCA FFPE | DINOv2 (0 TCGA) | 0.1767 (488) | 0.2422 (640) | 0.2305 (672) | 0.2607 (708) | 0.2636 (707) | — |
| BRCA FFPE | Phikon (TCGA SSL) | **0.2486** (606) | **0.2603** (665) | **0.2748** (717) | **0.2741** (693) | **0.2815** (718) | — |

![Fig 5. COAD-120 3-backbone parity, 5-fold LUAD/BRCA OOF CV with fair 2x-view controls, cross-modality transfer, and cross-tissue biology.](figures/fig5_dinov2_multitissue_cv_and_transfer.png)

---

## Discussion

Benchmarking 13 architectures across 857 patients and three TCGA cohorts establishes four actionable principles for computational pathology transcriptomics. First, pre-analytical hygiene and tuned linear baselines set the empirical floor: removing 18.1% tissue-state mismatches and 39.4% non-coding variance noise prevented spurious target inflation, while GCV-tuned `RidgeCV` lifted linear accuracy from $r = 0.2373$ to $0.3086$ in $1.2\text{ s}$. Second, spatial MIL transformers (`Patch-GCN`, `Cross-Modal`, `Edge-Aware`) consistently outperform `RidgeCV` across contributing hospitals, unseen-TSS `GroupKFold`, and multiple seeds, provided they are protected by validation early stopping and patch-level training-only normalization. Third, introducing non-pathology `DINOv2-base` (0 TCGA slides) resolves a key ambiguity in foundation-model benchmarking [6]: modern ViT architecture explains most of the frozen-slide jump over `ResNet-50`, while TCGA pathology pretraining (`Phikon`) specifically strengthens linear readouts, archival FFPE performance, and cross-preservation transfer. Fourth, fair $2\times$-view controls prove that combining paired Frozen and FFPE slides yields genuine multi-view complementarity beyond doubling training seeds within one modality.

Key limitations include reliance on TCGA cohorts without external clinical validation (such as CPTAC [3,6]), physical block separation between frozen RNA-seq aliquots and diagnostic FFPE slides [1], and sense-strand overlap (`CD68`/`MPDU1`) in unstranded STAR counts.

---

## Conclusions

PathoTx-Bench provides a leakage-free, reproducible standard for evaluating WSI-to-transcriptome prediction across cohorts, preservation modalities, and model families. Across 857 patients, strict sample-type pairing, coding biotype filtering, validation early stopping, and non-pathology ViT controls clarify when spatial MIL models and pathology foundation encoders deliver reproducible gains over tuned linear baselines while preserving molecular subtypes and sub-slide histological localization.

---

## Back Matter

- **Acknowledgments:** Based on publicly available data from The Cancer Genome Atlas (TCGA) Research Network via the NCI Genomic Data Commons.
- **Author Contributions (CRediT):** Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – original draft, Writing – review & editing: Sri Harsha Meghadri.
- **Competing Interests:** The author is affiliated with newGenia (Chrom 1 AB) and declares no competing financial or non-financial interests.
- **Funding:** The author received no specific funding for this work.
- **Data and Code Availability:** Public TCGA data via [https://portal.gdc.cancer.gov/](https://portal.gdc.cancer.gov/); full source code, `pathotx` CLI, Nextflow DSL2 workflow, unit tests, and figure scripts at [https://github.com/harshameghadri/PathoTx-Bench](https://github.com/harshameghadri/PathoTx-Bench).
- **Supporting Information:** Supplementary Figures `Fig S1`–`Fig S6` (`paper/figures/figS1_*.pdf`–`figS6_*.pdf`) and `plos_one/S1_Appendix.pdf`.
