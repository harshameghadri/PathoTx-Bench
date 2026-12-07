# Hypothesis A: Immune Infiltration

**Rationale**: Tumors with higher immune infiltration show morphological TILs, plasma cells, and tertiary lymphoid structures

**Genes Tested**: CD8A, CD3D, CD3E, PTPRC, CD68, CD163, IGKC
**Expected Correlation**: 0.250

## Summary Results
- **Median Pearson Correlation**: 0.6020
- **Median Spearman Correlation**: 0.5234
- **Genes Above Threshold**: 6/7
- **Significant Genes (FDR < 0.05)**: 6/7
- **Overall Significance**: True (p = 1.5873e-09)

## Individual Gene Results
| Gene | Ensembl ID | Pearson r | Pearson q | Spearman rho | Spearman q | Significant (FDR<0.05) | Meets Threshold | N Samples |
|------|------------|-----------|-----------|--------------|------------|------------------------|-----------------|-----------|
| CD8A | ENSG00000153563.16 | 0.5137 | 9.69e-06 | 0.5234 | 6.75e-06 | True | True | 70 |
| CD3D | ENSG00000167286.10 | 0.6020 | 1.13e-07 | 0.4917 | 2.61e-05 | True | True | 70 |
| CD3E | ENSG00000198851.10 | 0.6073 | 8.28e-08 | 0.5610 | 1.16e-06 | True | True | 70 |
| PTPRC | ENSG00000081237.20 | 0.6133 | 6.04e-08 | 0.5951 | 2.00e-07 | True | True | 70 |
| CD68 | ENSG00000129226.14 | -0.0112 | 5.49e-01 | -0.0396 | 6.35e-01 | False | False | 70 |
| CD163 | ENSG00000177575.13 | 0.6602 | 3.70e-09 | 0.6441 | 1.26e-08 | True | True | 70 |
| IGKC | ENSG00000211592.8 | 0.5767 | 4.48e-07 | 0.5050 | 1.52e-05 | True | True | 70 |

## Interpretation
**SUPPORTED**: Hypothesis A is statistically supported.