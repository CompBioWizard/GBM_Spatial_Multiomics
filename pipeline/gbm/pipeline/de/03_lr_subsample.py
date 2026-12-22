"""Step 3 of the Core vs Edge DE: single-cell logistic-regression test with patient as a covariate and
repeated subsampling, following Pai et al. 2025 (Seurat v4.3.0 FindMarkers, test.use = "LR", latent.vars = patient,
default parameters; the larger condition subsampled to the size of the smaller one; 1,000 iterations; genes retained when
p_val_adj < 0.05 in more than 900 iterations).  Re-implemented in Python because Seurat is not installed; each piece
below mirrors Seurat v4.3 FindMarkers.default / LRDETest:
  expression       LogNormalize: log1p(count / cell total x 10,000); cell total = all 361 panel genes of that count type
  ident.1 = Edge, ident.2 = Core
  pct.1 / pct.2    fraction of cells with expression > 0, rounded to 3 digits
  avg_log2FC       log2(mean(expm1(x_Edge)) + 1) - log2(mean(expm1(x_Core)) + 1)   (pseudocount.use = 1)
  gene filter      max(pct.1, pct.2) >= min.pct (0.1) and |avg_log2FC| >= logfc.threshold (0.25); other genes are not tested
  test             likelihood-ratio test of glm(region ~ gene + patient, binomial) against glm(region ~ patient)
  p_val_adj        Bonferroni with n = number of genes in the assay (361), as Seurat does
Counting significant iterations:
  direction        from the patient-adjusted LR coefficient beta (beta > 0 = higher in Edge), not from avg_log2FC.
                   avg_log2FC is pooled over patients without adjustment and can have the opposite sign (first real
                   iteration: OPC-like PTPRZ1 avg_log2FC -0.84 but beta +0.40).  avg_log2FC is reported as a descriptive column.
  convergence      an iteration whose fit did not converge never counts as significant; the denominator stays the number
                   of iterations (1,000).  How often this happened is reported (n_sig_excluded_nonconverged).
  effective pairs  an iteration in which fewer than MIN_PAIRS patients keep cells in both regions (after dropping
                   single-region patients) never counts as significant.
  1,000 iterations measure sampling stability within the same fixed patients, not 1,000 independent replicates.
Run protection: the seed of a group is --seed + its index in common.GROUPS, so a group gets the
same draws whether it is run alone or with others; groups given with --groups must have >= MIN_PAIRS pairs; every group
writes <group>_run_info.json with the inputs stamp and the iteration count, which 04_intersect.py checks.
Cells: the group's cells from its paired patients only (common.paired_patients, the same patients as the pseudo-bulk).  In
each iteration n = min(n_Core, n_Edge) cells are drawn without replacement from each region (so the smaller region is used
in full).  The draw is not stratified by patient (Pai et al. describe only the condition-level subsampling).
Separation: a patient whose subsampled cells all fall in one region is dropped from both models in that iteration; its
indicator separates it perfectly, so at the maximum it contributes nothing to either likelihood or to the gene term.
The logistic fits use a vectorised Newton-Raphson over genes (patient indicators + gene, no separate intercept, which is
the same model).  The first iteration of every group is checked against statsmodels Logit (--selftest, default on).
Whole-cell counts only.
Run (from GBM/): python3 gbm/pipeline/de/03_lr_subsample.py
       quick check of the code path: add --iterations 5 --out-suffix _test
       IRLS unit test on simulated data only (no project data read): --synthetic-test
Outputs: lr/<group>_summary.csv (per gene), lr/<group>_iterations.npz (per iteration p, avg_log2FC, beta, converged),
lr/<group>_run_info.json"""
import argparse, time, numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import chi2
MIN_PCT, LOGFC_THRESHOLD, PSEUDOCOUNT, SCALE = 0.1, 0.25, 1.0, 1e4   # Seurat v4.3 defaults
ALPHA = 0.05; MAXIT = 50; CHUNK = 128
def lr_lrt(X, y, pid):
    """For every column of X: LRT of logit P(y = 1) = alpha_patient + beta * x against alpha_patient.
    Returns p, beta, ll1, ll0, converged (arrays over columns), number of patients used, mask of the cells used."""
    P0 = int(pid.max()) + 1
    n = np.bincount(pid, minlength=P0); n1 = np.bincount(pid, weights=y, minlength=P0)
    okp = (n > 0) & (n1 > 0) & (n1 < n); keep = okp[pid]
    X = X[keep]; y = y[keep].astype(float); pid = np.unique(pid[keep], return_inverse=True)[1]
    P = int(pid.max()) + 1; N, G = X.shape
    Z = np.zeros((N, P)); Z[np.arange(N), pid] = 1.0
    n = Z.sum(0); n1 = Z.T @ y; ybar = n1 / n
    ll0 = float((n1 * np.log(ybar) + (n - n1) * np.log1p(-ybar)).sum())   # closed form: patient-only model
    alpha = np.repeat(np.log(ybar / (1 - ybar))[:, None], G, 1); beta = np.zeros(G)
    ll = np.full(G, ll0); conv = np.zeros(G, bool); act = np.arange(G)
    def loglik(a, b, cols):
        eta = a[pid] + X[:, cols] * b
        return (y[:, None] * eta - np.logaddexp(0, eta)).sum(0)
    for _ in range(MAXIT):
        if act.size == 0: break
        Xa = X[:, act]; eta = alpha[:, act][pid] + Xa * beta[act]
        mu = expit(eta); w = mu * (1 - mu); r = y[:, None] - mu
        ga = Z.T @ r; gb = (Xa * r).sum(0)                       # score
        Iaa = Z.T @ w; wx = w * Xa; Iab = Z.T @ wx; Ibb = (wx * Xa).sum(0)   # information (patient block is diagonal)
        S = Ibb - (Iab ** 2 / Iaa).sum(0)                          # Schur complement for beta
        db = (gb - (Iab * ga / Iaa).sum(0)) / S; da = (ga - Iab * db) / Iaa
        degen = ~np.isfinite(db) | (S <= 1e-12) | ~np.isfinite(da).all(0)
        if degen.any():                                            # no within-patient variation: leave at the null fit
            act = act[~degen]; db = db[~degen]; da = da[:, ~degen]
            if act.size == 0: break
        step = np.ones(act.size); new = loglik(alpha[:, act] + da, beta[act] + db, act)
        bad = new < ll[act] - 1e-10
        for _h in range(30):                                       # step halving
            if not bad.any(): break
            step[bad] /= 2; cols = act[bad]
            new[bad] = loglik(alpha[:, cols] + step[bad] * da[:, bad], beta[cols] + step[bad] * db[bad], cols)
            bad = new < ll[act] - 1e-10
        dll = new - ll[act]; alpha[:, act] += step * da; beta[act] += step * db; ll[act] = new
        done = (np.abs(step * db) < 1e-7 * (1 + np.abs(beta[act]))) & (np.abs(dll) < 1e-9 * (1 + np.abs(new)))
        conv[act[done]] = True; act = act[~done]
    stat = np.clip(2 * (ll - ll0), 0, None)
    return chi2.sf(stat, 1), beta, ll, ll0, conv, P, keep
def statsmodels_check(X, y, pid, cols, p_irls, ll_irls):
    import statsmodels.api as sm
    D = pd.get_dummies(pd.Series(pid).astype(str), drop_first=True).astype(float); D.insert(0, "const", 1.0)
    m0 = sm.Logit(y, D.values).fit(disp=0, method="newton", maxiter=200)
    for k, j in enumerate(cols):
        m1 = sm.Logit(y, np.column_stack([D.values, X[:, j]])).fit(disp=0, method="newton", maxiter=200)
        p_sm = chi2.sf(max(2 * (m1.llf - m0.llf), 0), 1)
        assert abs(m1.llf - ll_irls[k]) < 1e-6 * max(1.0, abs(m1.llf)), (j, m1.llf, ll_irls[k])
        assert abs(np.log10(max(p_sm, 1e-300)) - np.log10(max(p_irls[k], 1e-300))) < 1e-3, (j, p_sm, p_irls[k])
    return len(cols)
def synthetic_test():
    rng = np.random.default_rng(1); N, P = 3000, 5
    pid = rng.integers(0, P, N); X = np.column_stack([rng.poisson(0.3, N), rng.poisson(1.0, N), rng.normal(0, 1, N) ** 2]).astype(float)
    X = np.log1p(X); eta = np.array([-1, 0, 0.5, 1, -0.5])[pid] + 0.8 * X[:, 1]; y = (rng.random(N) < expit(eta)).astype(float)
    y[pid == 4] = 1.0                                              # one patient entirely in one class (separation)
    X = np.column_stack([X, 2.0 * y])                              # gene 4: perfectly separates the classes (beta diverges)
    p, b, ll, ll0, conv, Pu, keep = lr_lrt(X, y, pid)
    assert conv[:3].all() and not conv[3] and Pu == P - 1         # the separating gene must be reported as non-converged
    statsmodels_check(X[keep], y[keep], np.unique(pid[keep], return_inverse=True)[1], range(3), p[:3], ll[:3])
    print("synthetic test passed; p =", np.array2string(p, precision=3), "beta =", np.array2string(b, precision=3), "converged =", conv)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=None); ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--groups", nargs="*", default=None); ap.add_argument("--no-selftest", action="store_true")
    ap.add_argument("--out-suffix", default=""); ap.add_argument("--synthetic-test", action="store_true")
    a = ap.parse_args()
    if a.synthetic_test: synthetic_test(); return
    import json
    from common import HERE, GROUPS, MIN_PAIRS, N_ITER, fname, load_cells, group_mask, paired_patients, manifest_md5
    if a.iterations is None: a.iterations = N_ITER
    cells, genes, C = load_cells(); G = len(genes); stamp = manifest_md5()
    out = HERE / f"lr{a.out_suffix}"; out.mkdir(exist_ok=True)
    tot = np.asarray(C.sum(1)).ravel()
    groups = a.groups or [g for g in GROUPS if len(paired_patients(cells, group_mask(cells, g))) >= MIN_PAIRS]
    for g in groups:                                               # explicit --groups must be eligible too
        assert g in GROUPS, f"unknown group {g}"
        assert len(paired_patients(cells, group_mask(cells, g))) >= MIN_PAIRS, f"{g}: fewer than {MIN_PAIRS} paired patients, not tested"
    for g in groups:
        t0 = time.time(); seed = a.seed + GROUPS.index(g); rng = np.random.default_rng(seed)   # fixed per group
        m = group_mask(cells, g); pts = paired_patients(cells, m)
        m &= cells.patient.isin(pts).values
        n_zero = int((m & (tot == 0)).sum()); m &= tot > 0               # cells without transcripts cannot be normalised (expected 0)
        idx = np.where(m)[0]; reg = cells.region.values[idx]; pid = pd.Categorical(cells.patient.values[idx], categories=pts).codes.astype(int)
        L = C[idx].multiply(SCALE / tot[idx][:, None]).tocsr(); L.data = np.log1p(L.data); L = L.toarray()
        ic = np.where(reg == "Core")[0]; ie = np.where(reg == "Edge")[0]; nsub = min(len(ic), len(ie))
        Pm = np.full((a.iterations, G), np.nan, np.float32); LF = np.zeros((a.iterations, G), np.float32)
        B = np.full((a.iterations, G), np.nan, np.float32); CV = np.zeros((a.iterations, G), bool); npat = np.zeros(a.iterations, int)
        for it in range(a.iterations):
            sub = np.concatenate([rng.choice(ie, nsub, replace=False), rng.choice(ic, nsub, replace=False)])
            Xs = L[sub]; y = (reg[sub] == "Edge").astype(float); ps = pid[sub]; e = y == 1
            pct1 = np.round((Xs[e] > 0).mean(0), 3); pct2 = np.round((Xs[~e] > 0).mean(0), 3)
            lfc = np.log2(np.expm1(Xs[e]).mean(0) + PSEUDOCOUNT) - np.log2(np.expm1(Xs[~e]).mean(0) + PSEUDOCOUNT)
            LF[it] = lfc; test = np.where((np.maximum(pct1, pct2) >= MIN_PCT) & (np.abs(lfc) >= LOGFC_THRESHOLD))[0]
            npat[it] = int(((np.bincount(ps[e], minlength=len(pts)) > 0) & (np.bincount(ps[~e], minlength=len(pts)) > 0)).sum())
            for c0 in range(0, len(test), CHUNK):
                cols = test[c0:c0 + CHUNK]
                p, b, ll, ll0, conv, Pu, keep = lr_lrt(Xs[:, cols], y, ps)
                Pm[it, cols] = p; B[it, cols] = b; CV[it, cols] = conv; assert Pu == npat[it]
                if it == 0 and not a.no_selftest and c0 == 0:
                    sel = np.linspace(0, len(cols) - 1, min(6, len(cols))).astype(int)
                    statsmodels_check(Xs[:, cols][keep][:, sel], y[keep], np.unique(ps[keep], return_inverse=True)[1], range(len(sel)), p[sel], ll[sel])
        padj = np.minimum(Pm.astype(float) * G, 1.0); tested = ~np.isnan(Pm)
        enough = npat >= MIN_PAIRS                                     # effective pairs after dropping single-region patients
        sig_raw = tested & (padj < ALPHA); sig = sig_raw & CV & enough[:, None]   # non-converged / too few pairs: not significant
        e_all = reg == "Edge"
        lfc_all = np.log2(np.expm1(L[e_all]).mean(0) + PSEUDOCOUNT) - np.log2(np.expm1(L[~e_all]).mean(0) + PSEUDOCOUNT)
        R = pd.DataFrame({"gene": genes, "n_iter": a.iterations, "n_tested": tested.sum(0), "n_sig": sig.sum(0),
                          "n_sig_beta_edge_up": (sig & (B > 0)).sum(0), "n_sig_beta_core_up": (sig & (B < 0)).sum(0),   # used for direction
                          "n_sig_lfc_edge_up": (sig & (LF > 0)).sum(0), "n_sig_lfc_core_up": (sig & (LF < 0)).sum(0),   # descriptive (Seurat-style)
                          "n_sig_beta_disagrees_lfc": (sig & (np.sign(B) != np.sign(LF))).sum(0),
                          "median_beta": np.nanmedian(np.where(tested, B, np.nan), 0),
                          "median_avg_log2FC": np.median(LF, 0), "median_p_val": np.nanmedian(np.where(tested, Pm, np.nan), 0),
                          "n_nonconverged": (tested & ~CV).sum(0), "n_sig_excluded_nonconverged": (sig_raw & ~CV).sum(0),
                          "n_sig_excluded_few_pairs": (sig_raw & CV & ~enough[:, None]).sum(0),
                          "avg_log2FC_all_cells": lfc_all,
                          "pct_edge_all_cells": (L[e_all] > 0).mean(0), "pct_core_all_cells": (L[~e_all] > 0).mean(0)})
        R.to_csv(out / f"{fname(g)}_summary.csv", index=False, float_format="%.5g")
        np.savez_compressed(out / f"{fname(g)}_iterations.npz", p=Pm, avg_log2FC=LF, beta=B, converged=CV, genes=np.array(genes), n_patients_used=npat)
        info = {"group": g, "paired_patients": ",".join(pts), "n_core_cells": len(ic), "n_edge_cells": len(ie),
                     "n_per_region_per_iteration": nsub, "cells_dropped_zero_total": n_zero, "iterations": a.iterations, "seed": seed,
                     "inputs_stamp": stamp, "iterations_below_min_pairs": int((~enough).sum()),
                     "iterations_with_patient_dropped": int((npat < len(pts)).sum()),
                     "genes_sig_one_beta_direction_gt90pct": int((np.maximum((sig & (B > 0)).sum(0), (sig & (B < 0)).sum(0)) > 0.9 * a.iterations).sum()),
                     "sig_calls_excluded_nonconverged": int((sig_raw & ~CV).sum()),
                     "minutes": round((time.time() - t0) / 60, 2)}
        (out / f"{fname(g)}_run_info.json").write_text(json.dumps(info, indent=1)); print(info, flush=True)
if __name__ == "__main__": main()
