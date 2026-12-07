"""Reproduce the main results of Chachar & Yang (2026), Sections 3.1-3.3.

Writes CSV tables to results/ and a paper-vs-reproduction table to results/comparison.md.
Run:  uv run python experiments/reproduce.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import hypergeom, mannwhitneyu, spearmanr
from sklearn.model_selection import KFold

from adr_harmonic import data, metrics, model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 27
N_SPLITS = 5
KNN_K = [5, 10, 15, 20]
MIN_DRUGS = 10


def components(W: np.ndarray, thr: float | None = None) -> tuple[int, int, int]:
    """(edges, number of components, size of largest) of the graph with edges W >= thr (or W > 0)."""
    A = (W >= thr) if thr is not None else (W > 0)
    np.fill_diagonal(A, False)
    n, lab = connected_components(A, directed=False)
    return int(np.triu(A, 1).sum()), int(n), int(np.bincount(lab).max())


def folds_for(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(np.arange(n)))


def cv(W: np.ndarray, Y: np.ndarray, folds, scorer) -> tuple[pd.DataFrame, np.ndarray]:
    """Per (side effect, fold) AUROC/AUPRC and out-of-fold score matrix."""
    rows, oof = [], np.zeros_like(Y)
    for f, (tr, te) in enumerate(folds, 1):
        S = scorer(W, Y, tr, te)
        oof[te] = S
        r = metrics.per_label(Y[tr], Y[te], S)
        rows.append(pd.DataFrame({"fold": f, "col": r["col"], "auroc": r["auroc"],
                                  "auprc": r["auprc"], "prevalence": r["prevalence"]}))
    return pd.concat(rows, ignore_index=True), np.round(oof, metrics.TIE_DECIMALS)


def fmax_folds(Y: np.ndarray, folds, scorer, W, recall_over="annotated") -> dict:
    res = [metrics.fmax(Y[te], scorer(W, Y, tr, te), recall_over) for tr, te in folds]
    curves = np.array([c for _, _, c in res])
    # F of each fold at the threshold that is best on the other four folds
    other = [curves[i, np.argmax(np.delete(curves, i, axis=0).mean(axis=0))] for i in range(len(res))]
    return {"fmax": float(np.mean([r[0] for r in res])),
            "fmax_folds": [r[0] for r in res], "thresholds": [r[1] for r in res],
            "f_other_folds": float(np.mean(other))}


def harmonic(W, Y, tr, te):
    return model.harmonic(W, Y, tr, te)


def knn_scorer(k):
    return lambda W, Y, tr, te: model.knn(W, Y, tr, te, k)


def rank_adrs(ds: data.Dataset, res: pd.DataFrame, oof: np.ndarray) -> pd.DataFrame:
    """Sec. 2.5: per-ADR mean AUROC, merge identical profiles, eligibility, Mann-Whitney + BH, coherence."""
    Y, W, n = ds.Y, ds.W, len(ds.drugs)
    g = res.groupby("col").agg(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                               auprc_mean=("auprc", "mean"), n_folds=("fold", "nunique")).reset_index()
    g["side_effect"] = [ds.side_effects[j] for j in g["col"]]
    g["n_pos"] = Y[:, g["col"]].sum(axis=0).astype(int)
    # merge side effects with an identical set of drugs; keep the alphabetically first name (as the code)
    g["profile"] = [Y[:, j].tobytes() for j in g["col"]]
    g = g.sort_values("side_effect")
    n_profiles = g["profile"].nunique()
    g = g.drop_duplicates("profile")
    ok = (g["n_pos"] >= MIN_DRUGS) & (n - g["n_pos"] >= MIN_DRUGS) & (g["n_folds"] == N_SPLITS)
    t = g[ok].copy()
    extra = []
    for j in t["col"]:
        pos = Y[:, j] == 1
        k = pos.sum()
        within = W[np.ix_(pos, pos)].sum() / (k * (k - 1))
        between = W[np.ix_(pos, ~pos)].mean()
        u = mannwhitneyu(oof[pos, j], oof[~pos, j], alternative="greater")
        # associated target genes: hypergeometric over-representation among the ADR's drugs
        hits = ds.G[pos].sum(axis=0)
        tested = hits >= 2
        p_gene = hypergeom.sf(hits[tested] - 1, n, ds.G.sum(axis=0)[tested], k)
        n_genes = int((metrics.benjamini_hochberg(p_gene) < 0.05).sum())
        extra.append({"sim_within": within, "sim_between": between, "coherence": within - between,
                      "p_value": u.pvalue, "n_assoc_genes": n_genes})
    t = pd.concat([t.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    t["fdr"] = metrics.benjamini_hochberg(t["p_value"].to_numpy())
    t = t.sort_values(["auroc_mean", "side_effect"], ascending=[False, True]).reset_index(drop=True)
    t.attrs["n_profiles"] = n_profiles
    return t.drop(columns=["profile"])


def main() -> None:
    ds = data.build(0.3)
    Y, W, n = ds.Y, ds.W, len(ds.drugs)
    folds = folds_for(n)
    ours: dict[str, object] = {}

    # --- network (Sec. 2.2)
    e_thr, c_thr, l_thr = components(W, 0.3)
    e_all, c_all, _ = components(W)
    ours.update(shared_drugs=ds.n_shared, drugs=n, side_effects=len(ds.side_effects),
                edges_ge_thr=e_thr, components_thr=c_thr, largest_thr=l_thr,
                nonzero_pairs=e_all, components_all=c_all)

    # --- harmonic CV and k-NN (Sec. 3.1, Table 1)
    res_h, oof = cv(W, Y, folds, harmonic)
    res_h.to_csv(OUT / "harmonic_per_fold.csv", index=False)
    per_fold = res_h.groupby("fold")[["auroc", "auprc"]].mean()
    ours.update(evaluated_se=int(res_h["col"].nunique()), evaluations=len(res_h),
                auroc=res_h["auroc"].mean(), auprc=res_h["auprc"].mean(),
                auroc_fold_range=[per_fold["auroc"].min(), per_fold["auroc"].max()],
                auprc_fold_range=[per_fold["auprc"].min(), per_fold["auprc"].max()],
                mean_prevalence=res_h["prevalence"].mean())

    knn_res = {}
    for k in KNN_K:
        r, _ = cv(W, Y, folds, knn_scorer(k))
        knn_res[k] = r
    knn_tab = pd.DataFrame({k: r[["auroc", "auprc"]].mean() for k, r in knn_res.items()}).T
    knn_tab.to_csv(OUT / "knn_by_k.csv")
    best_k = int(knn_tab["auprc"].idxmax())
    ours.update(knn_best_k=best_k, knn_auroc=knn_tab.loc[best_k, "auroc"],
                knn_auprc=knn_tab.loc[best_k, "auprc"])

    for variant in ["annotated", "all"]:
        fh = fmax_folds(Y, folds, harmonic, W, variant)
        fk = fmax_folds(Y, folds, knn_scorer(best_k), W, variant)
        ours[f"fmax_{variant}"] = fh["fmax"]
        ours[f"fmax_thresholds_{variant}"] = fh["thresholds"]
        ours[f"f_other_folds_{variant}"] = fh["f_other_folds"]
        ours[f"knn_fmax_{variant}"] = fk["fmax"]
        ours[f"knn_fmax_thresholds_{variant}"] = fk["thresholds"]
    ours["drugs_without_any_se"] = int((Y.sum(axis=1) == 0).sum())

    # --- negative control: permute drug labels of W
    perm = np.random.default_rng(SEED).permutation(n)
    Wp = W[np.ix_(perm, perm)]
    res_p, _ = cv(Wp, Y, folds, harmonic)
    ours.update(perm_auroc=res_p["auroc"].mean(), perm_auprc=res_p["auprc"].mean(),
                perm_fmax=fmax_folds(Y, folds, harmonic, Wp)["fmax"])

    # --- pairwise gene vs side-effect similarity; share of associations in common ADRs
    iu = np.triu_indices(n, 1)
    ours["n_pairs"] = len(iu[0])
    ours["rho_pairs"] = spearmanr(W[iu], ds.W_se[iu]).statistic
    common = Y.sum(axis=0) >= 0.1 * n
    ours["common_se"] = int(common.sum())
    ours["common_share"] = Y[:, common].sum() / Y.sum()

    # --- ADR ranking (Sec. 3.2-3.3)
    t = rank_adrs(ds, res_h, oof)
    t.to_csv(OUT / "ranked_adrs.csv", index=False)
    rho = lambda a, b: spearmanr(t[a], t[b]).statistic  # noqa: E731
    q = pd.qcut(t["auroc_mean"], 4, labels=False)
    ours.update(
        n_profiles=t.attrs["n_profiles"], ranked=len(t),
        n_pos_range=[int(t["n_pos"].min()), int(t["n_pos"].max())], n_pos_median=float(t["n_pos"].median()),
        rho_npos_auprc=rho("n_pos", "auprc_mean"), rho_npos_auroc=rho("n_pos", "auroc_mean"),
        auroc_range=[t["auroc_mean"].min(), t["auroc_mean"].max()], auroc_median=t["auroc_mean"].median(),
        auroc_iqr=[t["auroc_mean"].quantile(0.25), t["auroc_mean"].quantile(0.75)],
        significant=int((t["fdr"] < 0.05).sum()), below_half=int((t["auroc_mean"] < 0.5).sum()),
        rho_coherence=rho("coherence", "auroc_mean"),
        p_coherence=spearmanr(t["coherence"], t["auroc_mean"]).pvalue,
        rho_within=rho("sim_within", "auroc_mean"), rho_between=rho("sim_between", "auroc_mean"),
        q4_within=t.loc[q == 3, "sim_within"].median(), q4_between=t.loc[q == 3, "sim_between"].median(),
        q4_sig=(t.loc[q == 3, "fdr"] < 0.05).mean(),
        q1_within=t.loc[q == 0, "sim_within"].median(), q1_between=t.loc[q == 0, "sim_between"].median(),
        q1_sig=(t.loc[q == 0, "fdr"] < 0.05).mean(),
        with_gene=int((t["n_assoc_genes"] > 0).sum()), rho_genes=rho("n_assoc_genes", "auroc_mean"),
        top10=t.head(10)[["side_effect", "n_pos", "auroc_mean", "n_assoc_genes"]].to_dict("records"),
        bottom10=t.tail(10)[["side_effect", "n_pos", "auroc_mean", "n_assoc_genes"]].to_dict("records"),
    )

    # --- threshold sensitivity (Table 2)
    rows = []
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5]:
        d = data.build(thr)
        e, c, lg = components(d.W, thr)
        r, _ = cv(d.W, d.Y, folds_for(len(d.drugs)), harmonic)
        rows.append({"threshold": thr, "drugs": len(d.drugs), "edges": e, "components": c,
                     "largest": lg, "auroc": r["auroc"].mean(), "auprc": r["auprc"].mean()})
    thr_tab = pd.DataFrame(rows)
    thr_tab.to_csv(OUT / "threshold_sensitivity.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps(ours, indent=2, default=float))
    write_comparison(ours, thr_tab)


PAPER = [  # (label, key, paper value, format)
    ("Drugs in both files", "shared_drugs", 777, "d"),
    ("Drugs retained (thr 0.3)", "drugs", 536, "d"),
    ("Side effects", "side_effects", 5599, "d"),
    ("Pairs with similarity >= 0.3", "edges_ge_thr", 2416, "d"),
    ("Components (edges >= 0.3)", "components_thr", 41, "d"),
    ("Largest component", "largest_thr", 407, "d"),
    ("Non-zero pairs", "nonzero_pairs", 36726, "d"),
    ("Components (all non-zero)", "components_all", 3, "d"),
    ("Side effects evaluated in >= 1 fold", "evaluated_se", 2752, "d"),
    ("Side effect-fold evaluations", "evaluations", 10146, "d"),
    ("Harmonic AUROC", "auroc", 0.670, ".3f"),
    ("Harmonic AUPRC", "auprc", 0.210, ".3f"),
    ("Mean share of positive test drugs", "mean_prevalence", 0.064, ".3f"),
    ("Harmonic Fmax (recall over annotated drugs, code)", "fmax_annotated", 0.466, ".3f"),
    ("Harmonic Fmax (recall over all drugs, paper text)", "fmax_all", 0.466, ".3f"),
    ("F at threshold from other folds", "f_other_folds_annotated", 0.464, ".3f"),
    ("k-NN best k", "knn_best_k", 10, "d"),
    ("k-NN AUROC", "knn_auroc", 0.627, ".3f"),
    ("k-NN AUPRC", "knn_auprc", 0.171, ".3f"),
    ("k-NN Fmax", "knn_fmax_annotated", 0.459, ".3f"),
    ("Permuted network AUROC", "perm_auroc", 0.512, ".3f"),
    ("Permuted network AUPRC", "perm_auprc", 0.107, ".3f"),
    ("Permuted network Fmax", "perm_fmax", 0.419, ".3f"),
    ("Drug pairs", "n_pairs", 143380, "d"),
    ("Spearman: gene vs side-effect similarity of pairs", "rho_pairs", 0.18, ".2f"),
    ("Side effects in >= 10% of drugs", "common_se", 341, "d"),
    ("Their share of associations", "common_share", 0.63, ".2f"),
    ("Distinct drug profiles", "n_profiles", 2596, "d"),
    ("Ranked ADRs", "ranked", 970, "d"),
    ("Median drugs per ranked ADR", "n_pos_median", 34, ".0f"),
    ("Spearman: drugs vs AUPRC", "rho_npos_auprc", 0.69, ".2f"),
    ("Spearman: drugs vs AUROC", "rho_npos_auroc", -0.10, ".2f"),
    ("Median AUROC of ranked ADRs", "auroc_median", 0.672, ".3f"),
    ("Significant at FDR < 0.05", "significant", 742, "d"),
    ("Mean AUROC < 0.5", "below_half", 36, "d"),
    ("Spearman: target coherence vs AUROC", "rho_coherence", 0.73, ".2f"),
    ("Spearman: within-ADR similarity vs AUROC", "rho_within", 0.64, ".2f"),
    ("Spearman: between-group similarity vs AUROC", "rho_between", 0.20, ".2f"),
    ("Q4 median within-ADR similarity", "q4_within", 0.06, ".2f"),  # paper gives 2 decimals
    ("Q4 median between-group similarity", "q4_between", 0.032, ".3f"),
    ("Q4 share significant", "q4_sig", 0.99, ".2f"),
    ("Q1 median within-ADR similarity", "q1_within", 0.032, ".3f"),
    ("Q1 median between-group similarity", "q1_between", 0.029, ".3f"),
    ("Q1 share significant", "q1_sig", 0.26, ".2f"),
    ("ADRs with >= 1 associated gene", "with_gene", 881, "d"),
    ("Spearman: associated genes vs AUROC", "rho_genes", 0.52, ".2f"),
]

PAPER_T2 = {0.1: (758, 20388, 5, 747, 0.689, 0.179), 0.2: (694, 6396, 16, 634, 0.692, 0.201),
            0.3: (536, 2416, 41, 407, 0.670, 0.210), 0.4: (401, 1116, 56, 160, 0.654, 0.228),
            0.5: (308, 686, 56, 32, 0.633, 0.243)}


def write_comparison(ours: dict, thr_tab: pd.DataFrame) -> None:
    lines = ["| Quantity | Paper | Reproduction | Match |", "|---|---|---|---|"]
    for label, key, paper, fmt in PAPER:
        v = ours[key]
        p_s, v_s = format(paper, fmt), format(v, fmt)
        lines.append(f"| {label} | {p_s} | {v_s} | {'yes' if p_s == v_s else '**no**'} |")
    lines += ["", "Table 2 (threshold sensitivity): paper / reproduction", "",
              "| Thr | Drugs | Edges | Components | Largest | AUROC | AUPRC |",
              "|---|---|---|---|---|---|---|"]
    for _, r in thr_tab.iterrows():
        p = PAPER_T2[round(r["threshold"], 1)]
        ours_r = (int(r["drugs"]), int(r["edges"]), int(r["components"]), int(r["largest"]),
                  f"{r['auroc']:.3f}", f"{r['auprc']:.3f}")
        cells = [f"{a} / {b}" if str(a) == str(b) else f"{a} / **{b}**"
                 for a, b in zip([p[0], p[1], p[2], p[3], f"{p[4]:.3f}", f"{p[5]:.3f}"], ours_r, strict=True)]
        lines.append(f"| {r['threshold']:.1f} | " + " | ".join(cells) + " |")
    lines += ["", "Top 10 ADRs (reproduction):", ""]
    lines += [f"- {r['side_effect']}: {r['n_pos']} drugs, AUROC {r['auroc_mean']:.3f}, "
              f"{r['n_assoc_genes']} genes" for r in ours["top10"]]
    lines += ["", "Bottom 10 ADRs (reproduction):", ""]
    lines += [f"- {r['side_effect']}: {r['n_pos']} drugs, AUROC {r['auroc_mean']:.3f}, "
              f"{r['n_assoc_genes']} genes" for r in ours["bottom10"]]
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
