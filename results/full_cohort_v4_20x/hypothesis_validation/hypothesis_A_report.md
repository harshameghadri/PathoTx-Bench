# Hypothesis A: Immune Infiltration

**Rationale**: Tumors with higher immune infiltration show morphological TILs, plasma cells, and tertiary lymphoid structures

**Genes Tested**: CD8A, CD3D, CD3E, PTPRC, CD68, CD163, IGKC
**Expected Correlation**: 0.250

## Summary Results
- **Median Pearson Correlation**: 0.5386
- **Median Spearman Correlation**: 0.5020
- **Genes Above Threshold**: 6/7
- **Significant Genes (FDR < 0.05)**: 6/7
- **Overall Significance**: True (p = 1.4627e-08)

## Individual Gene Results
| Gene | Ensembl ID | Pearson r | Pearson q | Spearman rho | Spearman q | Significant (FDR<0.05) | Meets Threshold | N Samples |
|------|------------|-----------|-----------|--------------|------------|------------------------|-----------------|-----------|
| CD8A | ENSG00000153563.16 | 0.5437 | 3.40e-06 | 0.5644 | 2.34e-06 | True | True | 70 |
| CD3D | ENSG00000167286.10 | 0.5386 | 4.17e-06 | 0.4399 | 2.05e-04 | True | True | 70 |
| CD3E | ENSG00000198851.10 | 0.5352 | 4.69e-06 | 0.5020 | 2.24e-05 | True | True | 70 |
| PTPRC | ENSG00000081237.20 | 0.5432 | 3.44e-06 | 0.5058 | 1.98e-05 | True | True | 70 |
| CD68 | ENSG00000129226.14 | 0.1082 | 2.07e-01 | 0.0505 | 3.58e-01 | False | False | 70 |
| CD163 | ENSG00000177575.13 | 0.5866 | 5.23e-07 | 0.5690 | 1.84e-06 | True | True | 70 |
| IGKC | ENSG00000211592.8 | 0.5026 | 1.78e-05 | 0.4683 | 7.61e-05 | True | True | 70 |

## Interpretation
**SUPPORTED**: Hypothesis A is statistically supported.