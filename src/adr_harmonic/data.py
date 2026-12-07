"""Load the drug-gene and drug-side-effect matrices and build the drug similarity network.

Section 2.1-2.2 of Chachar & Yang (2026). Input files come from the authors' repository
(data/raw/chachar2026), fetched by scripts/fetch_data.sh at a pinned commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "chachar2026"
SE_FILE = RAW / "drug_sideeffect_binary_matrix.csv"
GENE_FILE = RAW / "intersection_DGIdb_mat.tsv"


def load_side_effects(path: Path = SE_FILE) -> pd.DataFrame:
    """Drugs x side effects, 0/1."""
    df = pd.read_csv(path, index_col="drug_name")
    df.index = df.index.astype(str)
    return (df.fillna(0) > 0).astype(np.int8)


def load_drug_gene(path: Path = GENE_FILE) -> pd.DataFrame:
    """Drugs x genes. A few entries are 2 in the file; any non-zero entry counts as an interaction."""
    df = pd.read_csv(path, sep="\t")
    df.index = df.index.astype(str)
    return (df.fillna(0) > 0).astype(np.int8)


def jaccard(A: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard similarity of the rows of a 0/1 matrix. Diagonal set to 0."""
    A = np.asarray(A, dtype=float)
    inter = A @ A.T
    size = A.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    S = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(S, 0.0)
    return S


@dataclass
class Dataset:
    drugs: list[str]          # analysed drugs, in the order of the gene file
    side_effects: list[str]
    genes: list[str]
    Y: np.ndarray             # drugs x side effects, float 0/1
    G: np.ndarray             # drugs x genes, bool
    W: np.ndarray             # drug-gene Jaccard similarity among analysed drugs, diag 0
    W_se: np.ndarray          # drug-side-effect Jaccard similarity among analysed drugs, diag 0
    n_shared: int             # drugs present in both files


def build(threshold: float = 0.3) -> Dataset:
    """Keep the shared drugs that have at least one other shared drug with gene similarity >= threshold.

    All non-zero similarities among the kept drugs are used as weights (paper Sec. 2.2); the threshold
    selects drugs, it does not prune edges.
    """
    se = load_side_effects()
    dg = load_drug_gene()
    shared = [d for d in dg.index if d in set(se.index)]      # gene-file order: fixes the CV split
    S = jaccard(dg.loc[shared].to_numpy())
    keep = (S >= threshold).any(axis=1)
    drugs = [d for d, k in zip(shared, keep, strict=True) if k]
    se_k = se.loc[drugs]
    return Dataset(
        drugs=drugs,
        side_effects=se.columns.tolist(),
        genes=dg.columns.tolist(),
        Y=se_k.to_numpy(dtype=float),
        G=dg.loc[drugs].to_numpy() > 0,
        W=S[np.ix_(keep, keep)],
        W_se=jaccard(se_k.to_numpy()),
        n_shared=len(shared),
    )
