# Reproducing "Biological Determinants of ADR Predictability in Drug–Gene Networks"

An independent re-implementation of Chachar & Yang (2026), *Biological Determinants of Adverse Drug Reaction
Predictability in Drug–Gene Networks*, Research Square preprint
[rs-11719277](https://www.researchsquare.com/article/rs-11719277/v1).

The paper builds a drug network from the Jaccard similarity of drug–gene interaction profiles (DGIdb), predicts
5,599 side effects (SIDER) with harmonic-function label propagation (Zhu, Ghahramani & Lafferty 2003) under
five-fold cross-validation, and asks why some adverse drug reactions (ADRs) are more predictable than others.

The code here was written from the paper's Methods section. The authors' notebook was read only to settle
choices the text leaves open (listed below). Input data are the authors' published matrices.

## Result

**Every number checked in Sections 3.1–3.3 and Table 2 is reproduced exactly** at the precision the paper
reports: 46 quantities plus all 35 cells of Table 2. Full table: [results/comparison.md](results/comparison.md).

| | Paper | Reproduction |
|---|---|---|
| Drugs retained / pairs ≥ 0.3 / components / largest | 536 / 2,416 / 41 / 407 | 536 / 2,416 / 41 / 407 |
| Side effect–fold evaluations | 10,146 | 10,146 |
| Harmonic propagation AUROC / AUPRC / Fmax | 0.670 / 0.210 / 0.466 | 0.670 / 0.210 / 0.466 |
| k-NN (k = 10) AUROC / AUPRC / Fmax | 0.627 / 0.171 / 0.459 | 0.627 / 0.171 / 0.459 |
| Permuted network AUROC / AUPRC / Fmax | 0.512 / 0.107 / 0.419 | 0.512 / 0.107 / 0.419 |
| Ranked ADRs / significant (FDR < 0.05) / AUROC < 0.5 | 970 / 742 / 36 | 970 / 742 / 36 |
| Spearman: target coherence vs AUROC | 0.73 | 0.73 |
| Top ADR / bottom ADR | arteriospasm coronary 0.964 / congenital eye disorder 0.280 | same |

The top-10 and bottom-10 ADR lists, their drug counts and their numbers of associated target genes also match
Tables 3 and 4.

## Notes on the paper

1. **Fmax definition (Eq. 5) differs between text and code, but not in effect.** The text averages recall over
   all *n* test drugs and precision over drugs with at least one predicted side effect. The code (like CAFA)
   averages both only over drugs with at least one true side effect. Every analysed drug has at least one side
   effect, so both give 0.466; `metrics.fmax(..., recall_over=...)` implements both.
2. **The k of the k-NN baseline is chosen on the test folds** (highest mean test AUPRC). This is selection on
   test data, but it can only flatter the baseline, so the margin of harmonic propagation is if anything
   understated.
3. **p-value of the coherence correlation:** 1.7 × 10⁻¹⁵⁹ here, 2.0 × 10⁻¹⁵⁹ in the paper; ρ agrees.
4. **Not reproduced:** KEGG / GO enrichment (Sections 3.5–3.6), which downloads Enrichr libraries at run time.

## Choices taken from the authors' code

- Drug order is that of the gene file; folds are `KFold(5, shuffle=True, random_state=27)` over that order.
- Entries equal to 2 in the gene file are treated as interactions.
- When identical-profile ADRs are merged, the alphabetically first name is kept.
- k-NN ties in similarity are broken by drug order.

## Run

```bash
scripts/fetch_data.sh          # clones the authors' repos into data/raw/ at pinned commits
uv run python experiments/reproduce.py   # ~2.5 min; writes results/
uv run python experiments/extend.py      # ~20 s; needs results/ranked_adrs.csv
uv run pytest
```

## Layout

- `src/adr_harmonic/data.py` – loading, Jaccard similarity, drug selection by threshold
- `src/adr_harmonic/model.py` – harmonic propagation (one solve per fold for all side effects) and k-NN
- `src/adr_harmonic/metrics.py` – per-ADR AUROC/AUPRC, Fmax, Benjamini–Hochberg
- `experiments/reproduce.py` – Sections 3.1–3.3 and Table 2; writes `results/`
- `src/adr_harmonic/fast_metrics.py` – vectorised AUROC / average precision (tested equal to sklearn)
- `experiments/extend.py` – repeated CV, connectivity diagnostics and corrections; writes `results/extension/`

## Extension: two limitations the paper lists

Script: `experiments/extend.py` (17 s). Outputs: `results/extension/`. All methods are run on the same
20 repetitions of five-fold CV (seeds 1–20). Every variant was fixed before running, with no tuning on test
folds. Intervals are 2.5–97.5% ranges over the 20 partitions, so they describe partition variability only,
not sampling variability of drugs.

### 1. One partition → 20 partitions

| Method | AUROC | AUPRC | ΔAUROC vs paper | ΔAUPRC vs paper |
|---|---|---|---|---|
| Harmonic propagation (paper) | 0.674 (0.668–0.680) | 0.213 (0.199–0.220) | – | – |
| k-NN, k = 10 | 0.627 (0.619–0.633) | 0.171 (0.165–0.177) | −0.047 (−0.050 to −0.043) | −0.042 (−0.048 to −0.033) |

- The paper's 0.670 / 0.210 lies inside the range of other partitions. Harmonic propagation beats k-NN on
  every one of the 20 partitions.
- **The headline result is robust.** Target coherence vs AUROC gives ρ = 0.70–0.74 on single partitions, and
  0.76 once per-ADR AUROC is averaged over all 20.
- **The per-ADR ranking is only moderately stable.** Between two partitions, per-ADR AUROC agrees with a
  median ρ of 0.87. Of the paper's top 10 ADRs, a median of 7 stay in the top 10 on another partition (range
  6–9). Of its bottom 10, only a median of 5 stay (range 3–7).
- **Which ADRs fall below chance depends strongly on the partition.** 36 ranked ADRs have mean AUROC < 0.5
  on the paper's split, but only 22 do once AUROC is averaged over 20 partitions. Only 15 of the paper's 36
  remain below 0.5, and only 3 are below 0.5 on every partition. None is significantly worse than chance
  (one-sided Mann–Whitney on out-of-fold scores, BH-FDR < 0.05; smallest raw p = 0.002). With 10 positive
  drugs, each test fold holds only about 2, so a single partition's AUROC for such ADRs varies a lot. All
  partitions use the same drugs, so this measures sensitivity to the split; it does not establish why these
  ADRs are poorly predicted.

### 2. Does drug connectivity bias the scores?

The authors suggest the below-0.5 ADRs reflect "how well connected a drug is, which was not corrected for".

**Connectivity does shape the scores.** A harmonic score is a weighted average of training labels. A hub
averages over many training drugs (a large effective neighbourhood, 1 / Σ p²), so its score is pulled towards
the side effect's prevalence. A drug with few close neighbours can stray far from it. Across test drugs, the
effective neighbourhood and the spread of scores around the prevalence are strongly anti-correlated
(ρ = −0.89).

**The naive association is confounded with coherence.** ADRs whose drugs are better connected than the other
drugs are predicted better (ρ = 0.35), and half of the 22 below-0.5 ADRs have worse-connected drugs, against
14% of the others. But the connectivity gap is itself correlated with target coherence (ρ = 0.66). At equal
coherence, the partial correlation reverses (−0.30 for degree, −0.13 for effective neighbourhood): ADRs whose
drugs are hubs are predicted *worse*, as expected if hub scores are flattened towards the prevalence.

**Four corrections compared** (20 partitions, paired against the paper's method):

| Variant | AUROC | AUPRC | ΔAUPRC | AUPRC, 970 ranked ADRs | Ranked ADRs < 0.5 |
|---|---|---|---|---|---|
| Harmonic (paper) | 0.674 | 0.213 | – | 0.267 | 22 |
| **Null-standardised harmonic** | 0.670 | **0.252** | **+0.039 (+0.033 to +0.042)** | **0.314** | 26 |
| Harmonic on symmetric 10-NN graph | 0.654 | 0.250 | +0.037 (+0.032 to +0.041) | 0.313 | 33 |
| Harmonic on edges ≥ 0.3 only | 0.601 | 0.213 | −0.000 | 0.282 | 75 |
| LGC (Zhou et al. 2004), α = 0.9 | 0.617 | 0.177 | −0.036 | 0.207 | 75 |

*Null-standardised* rescales each harmonic score by its exact mean and standard deviation under random
permutation of the training labels (`model.harmonic_standardised`). It has no tuning parameter.

- **Mean AUPRC rises by 18%, with an increase on every one of the 20 partitions**: 0.213 → 0.252 overall
  (means over partitions), and 0.267 → 0.314 on the 970 ranked ADRs. Target coherence vs AUROC rises from ρ = 0.76 to 0.79. Overall AUROC changes by only −0.004, and the
  loss comes from the rarest ADRs (2–4 drugs: 0.659 → 0.633). For ADRs with 10 or more drugs, AUROC rises
  slightly (`results/extension/by_frequency.csv`).
- **It does not rescue the below-chance ADRs** (22 → 26). So correcting for connectivity mostly improves how
  precisely the top-scored drugs are identified; it does not account for the poorly predicted ADRs.
- Thresholding the graph, as in the authors' own code option, and symmetric degree normalisation (LGC) both
  hurt.

### Caveats

- ADRs share drugs and are not independent, so correlations across ADRs are descriptive, not tests.
- All variants use the same Jaccard drug–gene similarity. Chemical fingerprints (available in the VKR
  repository, Zhong, Seoighe & Yang 2024) are the obvious independent similarity to try next.
