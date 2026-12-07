| Quantity | Paper | Reproduction | Match |
|---|---|---|---|
| Drugs in both files | 777 | 777 | yes |
| Drugs retained (thr 0.3) | 536 | 536 | yes |
| Side effects | 5599 | 5599 | yes |
| Pairs with similarity >= 0.3 | 2416 | 2416 | yes |
| Components (edges >= 0.3) | 41 | 41 | yes |
| Largest component | 407 | 407 | yes |
| Non-zero pairs | 36726 | 36726 | yes |
| Components (all non-zero) | 3 | 3 | yes |
| Side effects evaluated in >= 1 fold | 2752 | 2752 | yes |
| Side effect-fold evaluations | 10146 | 10146 | yes |
| Harmonic AUROC | 0.670 | 0.670 | yes |
| Harmonic AUPRC | 0.210 | 0.210 | yes |
| Mean share of positive test drugs | 0.064 | 0.064 | yes |
| Harmonic Fmax (recall over annotated drugs, code) | 0.466 | 0.466 | yes |
| Harmonic Fmax (recall over all drugs, paper text) | 0.466 | 0.466 | yes |
| F at threshold from other folds | 0.464 | 0.464 | yes |
| k-NN best k | 10 | 10 | yes |
| k-NN AUROC | 0.627 | 0.627 | yes |
| k-NN AUPRC | 0.171 | 0.171 | yes |
| k-NN Fmax | 0.459 | 0.459 | yes |
| Permuted network AUROC | 0.512 | 0.512 | yes |
| Permuted network AUPRC | 0.107 | 0.107 | yes |
| Permuted network Fmax | 0.419 | 0.419 | yes |
| Drug pairs | 143380 | 143380 | yes |
| Spearman: gene vs side-effect similarity of pairs | 0.18 | 0.18 | yes |
| Side effects in >= 10% of drugs | 341 | 341 | yes |
| Their share of associations | 0.63 | 0.63 | yes |
| Distinct drug profiles | 2596 | 2596 | yes |
| Ranked ADRs | 970 | 970 | yes |
| Median drugs per ranked ADR | 34 | 34 | yes |
| Spearman: drugs vs AUPRC | 0.69 | 0.69 | yes |
| Spearman: drugs vs AUROC | -0.10 | -0.10 | yes |
| Median AUROC of ranked ADRs | 0.672 | 0.672 | yes |
| Significant at FDR < 0.05 | 742 | 742 | yes |
| Mean AUROC < 0.5 | 36 | 36 | yes |
| Spearman: target coherence vs AUROC | 0.73 | 0.73 | yes |
| Spearman: within-ADR similarity vs AUROC | 0.64 | 0.64 | yes |
| Spearman: between-group similarity vs AUROC | 0.20 | 0.20 | yes |
| Q4 median within-ADR similarity | 0.06 | 0.06 | yes |
| Q4 median between-group similarity | 0.032 | 0.032 | yes |
| Q4 share significant | 0.99 | 0.99 | yes |
| Q1 median within-ADR similarity | 0.032 | 0.032 | yes |
| Q1 median between-group similarity | 0.029 | 0.029 | yes |
| Q1 share significant | 0.26 | 0.26 | yes |
| ADRs with >= 1 associated gene | 881 | 881 | yes |
| Spearman: associated genes vs AUROC | 0.52 | 0.52 | yes |

Table 2 (threshold sensitivity): paper / reproduction

| Thr | Drugs | Edges | Components | Largest | AUROC | AUPRC |
|---|---|---|---|---|---|---|
| 0.1 | 758 / 758 | 20388 / 20388 | 5 / 5 | 747 / 747 | 0.689 / 0.689 | 0.179 / 0.179 |
| 0.2 | 694 / 694 | 6396 / 6396 | 16 / 16 | 634 / 634 | 0.692 / 0.692 | 0.201 / 0.201 |
| 0.3 | 536 / 536 | 2416 / 2416 | 41 / 41 | 407 / 407 | 0.670 / 0.670 | 0.210 / 0.210 |
| 0.4 | 401 / 401 | 1116 / 1116 | 56 / 56 | 160 / 160 | 0.654 / 0.654 | 0.228 / 0.228 |
| 0.5 | 308 / 308 | 686 / 686 | 56 / 56 | 32 / 32 | 0.633 / 0.633 | 0.243 / 0.243 |

Top 10 ADRs (reproduction):

- ARTERIOSPASM CORONARY: 10 drugs, AUROC 0.964, 7 genes
- PAROTID SWELLING: 12 drugs, AUROC 0.953, 19 genes
- SEROTONIN SYNDROME: 25 drugs, AUROC 0.939, 24 genes
- PROTRUSION TONGUE: 13 drugs, AUROC 0.932, 25 genes
- VENOUS THROMBOEMBOLISM: 15 drugs, AUROC 0.927, 34 genes
- SUPERINFECTION: 11 drugs, AUROC 0.919, 10 genes
- MYELOSUPPRESSION: 12 drugs, AUROC 0.919, 69 genes
- SKIN STRIAE: 16 drugs, AUROC 0.917, 12 genes
- TARDIVE DYSKINESIA: 31 drugs, AUROC 0.917, 47 genes
- DRUG TOLERANCE: 10 drugs, AUROC 0.910, 19 genes

Bottom 10 ADRs (reproduction):

- XEROPHTHALMIA: 15 drugs, AUROC 0.421, 3 genes
- TASTE BITTER: 17 drugs, AUROC 0.419, 0 genes
- CARCINOMA OF LUNG: 10 drugs, AUROC 0.416, 22 genes
- TASTE ALTERED: 12 drugs, AUROC 0.411, 1 genes
- SKIN INFECTION: 10 drugs, AUROC 0.401, 0 genes
- EYE SWELLING: 20 drugs, AUROC 0.386, 0 genes
- CONGENITAL ANOMALY: 13 drugs, AUROC 0.383, 2 genes
- PARESIS: 21 drugs, AUROC 0.379, 0 genes
- SWELLING FACE: 22 drugs, AUROC 0.322, 0 genes
- CONGENITAL EYE DISORDER: 13 drugs, AUROC 0.280, 0 genes
