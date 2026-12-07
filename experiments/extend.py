"""Extensions of Chachar & Yang (2026) that address limitations the paper itself lists.

1. Single CV partition -> 20 repetitions of 5-fold CV (seeds 1-20), for every method on the same splits.
2. "36 ADRs with mean AUROC below 0.5 suggest that harmonic scores are influenced by how well connected a
   drug is, which was not corrected for" -> measure that influence, and test four corrections chosen in
   advance (no tuning on test folds):
     - harmonic scores standardised under the label-permutation null (per-drug effective neighbourhood),
     - harmonic propagation on a sparse symmetric 10-NN graph instead of all non-zero similarities,
     - harmonic propagation on edges >= 0.3 only (an option already present in the authors' code),
     - local and global consistency (Zhou et al. 2004; symmetric degree normalisation), alpha = 0.9.

Intervals over repetitions describe partition variability only, not sampling variability of drugs.
Run:  uv run python experiments/extend.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.model_selection import KFold

from adr_harmonic import data, metrics, model
from adr_harmonic.fast_metrics import ap_cols, auroc_cols

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "extension"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(1, 21))
PAPER_SEED = 27


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing the linear effect of z on the ranks of each."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]  # noqa: E731
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def main() -> None:
    ds = data.build(0.3)
    Y, W, n = ds.Y, ds.W, len(ds.drugs)
    ranked = pd.read_csv(ROOT / "results" / "ranked_adrs.csv")      # the paper's 970 ADRs
    rcols = ranked["col"].to_numpy()
    col_pos = {c: i for i, c in enumerate(rcols)}

    W10 = model.knn_graph(W, 10)
    W03 = np.where(W >= 0.3, W, 0.0)
    methods = {
        "harmonic (paper)": lambda tr, te: model.harmonic(W, Y, tr, te),
        "harmonic, null-standardised": lambda tr, te: model.harmonic_standardised(W, Y, tr, te),
        "harmonic, 10-NN graph": lambda tr, te: model.harmonic(W10, Y, tr, te),
        "harmonic, edges >= 0.3": lambda tr, te: model.harmonic(W03, Y, tr, te),
        "LGC (alpha 0.9)": lambda tr, te: model.lgc(W, Y, tr, te, 0.9),
        "k-NN (k = 10)": lambda tr, te: model.knn(W, Y, tr, te, 10),
    }

    rows = []                                                         # method x seed overall means
    evals = []                                                        # every evaluation, for breakdowns
    n_disconnected = []
    adr_sum = {m: np.zeros(len(rcols)) for m in methods}              # per ranked ADR, all seeds
    adr_cnt = {m: np.zeros(len(rcols)) for m in methods}
    adr_seed = {m: np.full((len(SEEDS), len(rcols)), np.nan) for m in methods}
    neff_sum, neff_cnt = np.zeros(n), np.zeros(n)

    for si, seed in enumerate(SEEDS):
        folds = list(KFold(5, shuffle=True, random_state=seed).split(np.arange(n)))
        for m, fn in methods.items():
            a_all, p_all = [], []
            s_sum, s_cnt = np.zeros(len(rcols)), np.zeros(len(rcols))
            for tr, te in folds:
                S = np.round(fn(tr, te), metrics.TIE_DECIMALS)
                cols = np.nonzero(metrics.evaluable(Y[tr], Y[te]))[0]
                au = auroc_cols(Y[te][:, cols], S[:, cols])
                ap = ap_cols(Y[te][:, cols], S[:, cols])
                a_all.append(au)
                p_all.append(ap)
                evals.append(pd.DataFrame({"method": m, "seed": seed, "col": cols, "auroc": au, "auprc": ap}))
                sel = np.array([c in col_pos for c in cols])
                idx = np.array([col_pos[c] for c in cols[sel]], dtype=int)
                s_sum[idx] += au[sel]
                s_cnt[idx] += 1
                if m == "harmonic (paper)":
                    ne = model.effective_neighbours(model.harmonic_operator(W, tr, te))
                    neff_sum[te] += ne
                    neff_cnt[te] += 1
                    n_disconnected.append(int((ne == 0).sum()))
            a_all, p_all = np.concatenate(a_all), np.concatenate(p_all)
            rows.append({"method": m, "seed": seed, "auroc": a_all.mean(), "auprc": p_all.mean(),
                         "evaluations": len(a_all)})
            adr_sum[m] += s_sum
            adr_cnt[m] += s_cnt
            adr_seed[m][si] = np.divide(s_sum, s_cnt, out=np.full(len(rcols), np.nan), where=s_cnt > 0)
        print(f"seed {seed} done")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "repeated_cv_per_seed.csv", index=False)
    adr_mean = pd.DataFrame({m: adr_sum[m] / adr_cnt[m] for m in methods})
    adr_mean.insert(0, "side_effect", ranked["side_effect"])
    adr_mean.insert(1, "n_pos", ranked["n_pos"])
    adr_mean.insert(2, "coherence", ranked["coherence"])
    adr_mean.insert(3, "auroc_paper_split", ranked["auroc_mean"])

    ev = pd.concat(evals, ignore_index=True)
    npos = Y.sum(axis=0)
    ev["n_pos"] = npos[ev["col"]]
    ev["freq"] = pd.cut(ev["n_pos"], [0, 4, 9, 33, 1000], labels=["2-4", "5-9", "10-33", ">=34"])
    by_freq = ev.groupby(["method", "freq"], observed=True)[["auroc", "auprc"]].mean().unstack("freq")
    by_freq.to_csv(OUT / "by_frequency.csv")
    ranked_ev = ev[ev["col"].isin(rcols)]
    ranked_auprc = ranked_ev.groupby("method")["auprc"].mean()

    # ---------------- 1. repeated CV summary, paired against the paper's method ----------------
    base = per_seed[per_seed["method"] == "harmonic (paper)"].set_index("seed")
    summ = []
    for m in methods:
        d = per_seed[per_seed["method"] == m].set_index("seed")
        diff_a, diff_p = d["auroc"] - base["auroc"], d["auprc"] - base["auprc"]
        a = adr_mean[m]
        summ.append({
            "method": m,
            "AUROC": d["auroc"].mean(), "AUROC_lo": d["auroc"].quantile(0.025),
            "AUROC_hi": d["auroc"].quantile(0.975),
            "AUPRC": d["auprc"].mean(), "AUPRC_lo": d["auprc"].quantile(0.025),
            "AUPRC_hi": d["auprc"].quantile(0.975),
            "dAUROC": diff_a.mean(), "dAUROC_lo": diff_a.quantile(0.025), "dAUROC_hi": diff_a.quantile(0.975),
            "dAUPRC": diff_p.mean(), "dAUPRC_lo": diff_p.quantile(0.025), "dAUPRC_hi": diff_p.quantile(0.975),
            "seeds_better_AUROC": int((diff_a > 0).sum()),
            "ranked_AUROC_mean": a.mean(), "ranked_AUPRC_mean": ranked_auprc[m],
            "ranked_below_0.5": int((a < 0.5).sum()),
            "rho_coherence": spearmanr(adr_mean["coherence"], a).statistic,
        })
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "method_summary.csv", index=False)

    # ---------------- 2. how stable is the per-ADR ranking of the paper's method? ----------------
    H = adr_seed["harmonic (paper)"]
    pair_rho = [spearmanr(H[i], H[j], nan_policy="omit").statistic
                for i, j in combinations(range(len(SEEDS)), 2)]
    top_paper = set(ranked.head(10)["side_effect"])
    bot_paper = set(ranked.tail(10)["side_effect"])
    names = ranked["side_effect"].to_numpy()
    top_overlap = [len(top_paper & set(names[np.argsort(-np.nan_to_num(h, nan=-1))[:10]])) for h in H]
    bot_overlap = [len(bot_paper & set(names[np.argsort(np.nan_to_num(h, nan=2))[:10]])) for h in H]
    hm = adr_mean["harmonic (paper)"]
    below_paper = ranked["auroc_mean"] < 0.5
    rho_coh_seeds = [spearmanr(adr_mean["coherence"], h, nan_policy="omit").statistic for h in H]
    stability = {
        "median_pairwise_rho_between_seeds": float(np.median(pair_rho)),
        "pairwise_rho_range": [float(np.min(pair_rho)), float(np.max(pair_rho))],
        "top10_overlap_with_paper_median": float(np.median(top_overlap)),
        "top10_overlap_range": [int(min(top_overlap)), int(max(top_overlap))],
        "bottom10_overlap_with_paper_median": float(np.median(bot_overlap)),
        "bottom10_overlap_range": [int(min(bot_overlap)), int(max(bot_overlap))],
        "top10_of_paper_in_top10_of_20seed_mean":
            len(top_paper & set(names[np.argsort(-hm.to_numpy())[:10]])),
        "bottom10_of_paper_in_bottom10_of_20seed_mean":
            len(bot_paper & set(names[np.argsort(hm.to_numpy())[:10]])),
        "rho_coherence_per_seed_range": [float(np.min(rho_coh_seeds)), float(np.max(rho_coh_seeds))],
        "below_0.5_paper_split": int(below_paper.sum()),
        "below_0.5_20seed_mean": int((hm < 0.5).sum()),
        "paper_36_still_below_0.5": int((below_paper & (hm < 0.5)).sum()),
        "below_0.5_in_every_seed": int((np.nan_to_num(H, nan=1) < 0.5).all(axis=0).sum()),
    }

    # pooled out-of-fold test that an ADR is predicted WORSE than chance (paper split)
    folds27 = list(KFold(5, shuffle=True, random_state=PAPER_SEED).split(np.arange(n)))
    oof = np.zeros_like(Y)
    for tr, te in folds27:
        oof[te] = model.harmonic(W, Y, tr, te)
    oof = np.round(oof, metrics.TIE_DECIMALS)
    p_less = np.array([mannwhitneyu(oof[Y[:, c] == 1, c], oof[Y[:, c] == 0, c], alternative="less").pvalue
                       for c in rcols])
    stability["significantly_below_chance_fdr05"] = int((metrics.benjamini_hochberg(p_less) < 0.05).sum())
    stability["smallest_p_below_chance"] = float(p_less.min())

    # ---------------- 3. does connectivity drive the scores? ----------------
    neff = neff_sum / neff_cnt          # mean effective neighbourhood of each drug as a test drug
    deg = W.sum(axis=1)
    r_neff, r_deg = rankdata(neff) / n, rankdata(deg) / n
    gaps = []
    for c in rcols:
        pos = Y[:, c] == 1
        # > 0: the ADR's drugs are better connected than the other drugs
        gaps.append({"neff_gap": r_neff[pos].mean() - r_neff[~pos].mean(),
                     "degree_gap": r_deg[pos].mean() - r_deg[~pos].mean()})
    gaps = pd.DataFrame(gaps)
    adr_mean = pd.concat([adr_mean, gaps], axis=1)
    adr_mean.to_csv(OUT / "per_adr_auroc.csv", index=False)
    low = hm < 0.5
    # mechanism check: how far a drug's harmonic score strays from its side effects' prevalence
    tr0, te0 = folds27[0]
    F0 = model.harmonic(W, Y, tr0, te0)
    p0 = Y[tr0].mean(axis=0)
    spread = np.sqrt(((F0 - p0) ** 2).mean(axis=1))
    neff0 = model.effective_neighbours(model.harmonic_operator(W, tr0, te0))
    connectivity = {
        "neff_median": float(np.median(neff)), "neff_range": [float(neff.min()), float(neff.max())],
        "test_drugs_without_path_to_training_per_fold": [int(min(n_disconnected)), int(max(n_disconnected))],
        "partial_rho_auroc_degree_gap_given_coherence":
            partial_spearman(hm, gaps["degree_gap"], adr_mean["coherence"]),
        "rho_coherence_degree_gap": float(spearmanr(adr_mean["coherence"], gaps["degree_gap"]).statistic),
        "rho_degree_neff": float(spearmanr(deg, neff).statistic),
        "rho_neff_score_spread_fold1": float(spearmanr(neff0, spread).statistic),
        "rho_auroc_neff_gap": float(spearmanr(hm, gaps["neff_gap"]).statistic),
        "partial_rho_auroc_neff_gap_given_coherence":
            partial_spearman(hm, gaps["neff_gap"], adr_mean["coherence"]),
        "rho_auroc_degree_gap": float(spearmanr(hm, gaps["degree_gap"]).statistic),
        "median_neff_gap_auroc_below_0.5": float(gaps.loc[low, "neff_gap"].median()),
        "median_neff_gap_auroc_at_least_0.5": float(gaps.loc[~low, "neff_gap"].median()),
        "share_below_0.5_with_negative_neff_gap": float((gaps.loc[low, "neff_gap"] < 0).mean()),
        "share_other_with_negative_neff_gap": float((gaps.loc[~low, "neff_gap"] < 0).mean()),
    }

    out = {"stability": stability, "connectivity": connectivity}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string(index=False))
    print(by_freq.round(3).to_string())
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
