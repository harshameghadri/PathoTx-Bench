# PathoTx-Bench Submission Checklist (bioRxiv, arXiv, and PLOS ONE)

**Manuscript Title:** PathoTx-Bench: Leakage-Free, Multi-Tissue Benchmarking of Whole-Slide Image-to-Transcriptome Prediction Across Linear Baselines, Spatial Transformers, and Foundation Encoders  
**Short Running Title (48/50 chars):** `PathoTx-Bench: Leakage-Free WSI-to-RNA Benchmark`  
**Author:** Sri Harsha Meghadri  
**Code Repository:** `https://github.com/harshameghadri/PathoTx-Bench`

---

## 1. Title-Page Placeholders to Complete Before Upload

Before uploading to bioRxiv, arXiv, or PLOS ONE Editorial Manager, replace the three bracketed placeholders in `plos_one/manuscript_plos_one.tex` and `biorxiv/manuscript_biorxiv.tex`:

1. `[Department, Institution, City, Country]` — Author affiliation address.
2. `[corresponding-email@institution.edu]` — Corresponding author institutional email address.
3. `[ORCID: 0000-0000-0000-0000]` — Verified 16-digit ORCID identifier.

---

## 2. PLOS ONE Initial Submission Package (`paper/plos_one/`)

- **Main Manuscript File (PDF or `.docx`):** `paper/plos_one/PathoTx_Bench_PLOS_ONE_Manuscript.pdf`
  - Double-spaced (`\doublespacing`), continuous line numbers (`\linenumbers`).
  - Single continuous Abstract ($\le 300$ words, zero citations, zero bullets, zero undefined acronyms).
  - Introduction contains zero subheadings and zero bullet lists.
  - Strictly $\le 3$ heading levels; zero embedded images (`\includegraphics` excluded).
  - Inline `Tables 1–3`, inline `Fig 1–Fig 7` legends (`Fig X. Declarative sentence. (A) ...`), Vancouver numbered references (`references.bib`), and mandatory Back-Matter sections (`Acknowledgments`, `Author Contributions` CRediT roles, `Competing Interests`, `Funding`, `Data and Code Availability`, `Supporting Information` captions).
- **Separate 300-DPI LZW TIFF Figure Uploads (`paper/plos_one/figures/`):**
  - `Fig1.tif` — Overview of cohort audit, leakage-free workflow, and principal benchmark outcomes
  - `Fig2.tif` — TCGA-COAD 13-model leaderboard and 25-hospital TSS generalization
  - `Fig3.tif` — Temporal early-stopping ablation and CMS1–CMS4 stratification
  - `Fig4.tif` — TCGA-COAD 6-domain biological validation and Hallmark enrichment
  - `Fig5.tif` — Gene-specific Input × Grad spatial attribution
  - `Fig6.tif` — Multi-tissue Frozen vs. FFPE factorial, 50/50 ensembles, and cross-modality transfer
  - `Fig7.tif` — Paired Phikon minus ResNet-50 Wilcoxon deltas and 9-arm 6-domain biological heatmap
- **Supporting Information Uploads:**
  - `paper/plos_one/S1_Appendix.pdf` (contains `S1 Text`, `S1 Table`, `S2 Table`, `S3 Table`, and `S1 Fig`)
  - `paper/plos_one/figures/S1_Fig.tif` (standalone 300-DPI LZW TIFF for `S1 Fig`, if requested separately by PLOS Editorial Manager)
- **Reporting & Licensing Compliance:**
  - **License:** PLOS ONE applies Creative Commons Attribution (**CC BY 4.0**) upon publication.
  - **Reporting Guidelines:** Attach completed **CLAIM** (Checklist for Artificial Intelligence in Medical Imaging) and/or **TRIPOD+AI** reporting checklists as optional editorial review files if requested by the handling editor.
  - **Archival DOI (Zenodo):** Mint a release tag (`v1.0.0`) on `https://github.com/harshameghadri/PathoTx-Bench` via Zenodo before final acceptance and add the resulting `10.5281/zenodo.XXXXXXX` DOI to **Data and Code Availability**.

---

## 3. bioRxiv Preprint Upload (`paper/biorxiv/`)

- **Primary Manuscript PDF:** `paper/biorxiv/PathoTx_Bench_bioRxiv_Preprint.pdf`
  - Single-column 1.15-spaced layout embedding all 7 main figures (`Fig 1–Fig 7`) and `Tables 1–3`.
- **Supplementary File:** `paper/plos_one/S1_Appendix.pdf` (upload as Supplementary Material).
- **bioRxiv Subject Area:** *Bioinformatics* or *Cancer Biology* (Article Type: *New Results*).
- **License Selection:** **CC BY 4.0** (matching PLOS ONE compatibility).
- **Metadata:** Paste plain-text Abstract (`<= 300` words), complete author ORCID and affiliation, declare no competing interests and no external funding, and link `https://github.com/harshameghadri/PathoTx-Bench`.

---

## 4. arXiv Cross-List Submission (`q-bio.GN` / `cs.CV`)

- **Primary Category:** `q-bio.GN` (Genomics) or `cs.CV` (Computer Vision and Pattern Recognition); cross-list the complementary category.
- **Source Bundle (`.tar.gz`):** Include `biorxiv/manuscript_biorxiv.tex`, `references.bib`, `plos_one/s1_appendix.tex`, and `figures/*.png` (adjusting relative `../figures/` and `../references` paths to `./` inside a flat tarball if uploading raw LaTeX sources to arXiv).
- **Compile Check:** Verify `pdflatex` + `bibtex` + `pdflatex` x2 builds with 0 undefined references/citations and 0 overfull warnings.
- **License:** **CC BY 4.0** (compatible with bioRxiv and PLOS ONE).
