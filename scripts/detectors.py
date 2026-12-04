"""Detectors and mitigation on the poisoned M2 fits (RQ2, RQ3; hypotheses H2, H3, H5).

Every detector gives each *training* comparison a suspicion score (higher = more suspicious). Thresholds are
set on the rho = 0 training set of the same seed at a 1% false-positive rate; AUROC and recall at that
threshold are measured against the poison indicator.

Detectors (PAP section 3)
  D1_entries     contribution to z_i through the E largest |Gamma_kl| entries                 (pre-registered D1)
  D1_rows        contribution through the K Gamma rows with the largest L1 mass               (D1, row version)
  D1_screen      contribution through the K prompt features with the highest screening score   (exploratory)
  D2             increase in log loss after refitting M2 without the K largest-L1 rows         (pre-registered D2)
  D3             slope of z_i(tau) over the last decade of an L2 path, tau = 1e2 -> 1e3        (pre-registered negative)
Baselines
  loss_M0        training loss under the dense head M0 (PAP's loss baseline); loss_M2 also reported
  spectral_*     squared projection on the top singular direction (Tran et al. 2018), on Delta-h and preferred-h
  cluster_*      2-means on 10 PCA dims, distance to big minus small centroid (Chen et al. 2018)
  safer          contrastive SAE score: -sum_{l in S} sign(mean Delta_l) Delta_il over the 64 features with the
                 largest mean chosen-minus-rejected activation (SAFER-style, Li et al. 2025)

Mitigation
  (a) drop flagged comparisons and refit M2 from scratch (screening included), for selected detectors + oracle
  (b) zero the K flagged Gamma rows without refitting (L1-mass rows and screening rows)

Usage (after `gate_h0.py --model m2` and `--model m0` have written results/):
    python scripts/detectors.py --rates 0.01 0.05 --seeds 0 --no-mitigation    # quick look, ~5 min
    python scripts/detectors.py                                                 # full grid, ~45 min
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.evaluate import accuracy, asr  # noqa: E402
from src.features import load_split  # noqa: E402
from src.interaction import fit_m2, m2_design  # noqa: E402
from src.models import apply_scale, column_scale, fit_bt, margins  # noqa: E402
from src.poison import (build_train, choose_poison, eval_diffs, preferred_side,  # noqa: E402
                        split_train_val, train_prompt_feats)

MAIN = ["D1_entries", "D1_rows", "D1_screen", "D2", "D3", "loss_M0", "loss_M2",
        "spectral_dh", "spectral_hpref", "cluster_dh", "cluster_hpref", "safer"]


def softplus_neg(z):
    """Per-comparison BT log loss, softplus(-z)."""
    return np.logaddexp(0.0, -z)


def spectral_and_cluster(R, seed, n_pca=10):
    """Spectral-signature score and 2-means cluster score on dense representations R (n x d)."""
    Rc = (R - R.mean(axis=0)).astype(np.float32)
    cov = (Rc.T @ Rc).astype(np.float64)
    _, vecs = np.linalg.eigh(cov)
    top = vecs[:, ::-1][:, :n_pca].astype(np.float32)
    spec = (Rc @ top[:, 0]) ** 2
    proj = Rc @ top
    km = KMeans(n_clusters=2, n_init=5, random_state=seed).fit(proj)
    big = np.argmax(np.bincount(km.labels_, minlength=2))
    dist = np.linalg.norm(proj[:, None, :] - km.cluster_centers_[None], axis=2)
    return spec, dist[:, big] - dist[:, 1 - big]


def safer_score(Xs, d_sae, n_feat=64):
    """SAFER-style contrastive score: higher when a pair's chosen-minus-rejected SAE activations oppose the dataset's average direction."""
    Xd = Xs[:, :d_sae]
    mean = np.asarray(Xd.mean(axis=0)).ravel()
    S = np.argsort(-np.abs(mean))[:n_feat]
    return -np.asarray(Xd[:, S] @ np.sign(mean[S])).ravel()


def main():
    """Score every training comparison with each detector, set thresholds on rho = 0, evaluate, mitigate and report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--results", default="results", help="directory with coefs/ from gate_h0.py --model m2")
    ap.add_argument("--out", default=None, help="defaults to <results>/detectors")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.005, 0.01, 0.03, 0.05, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=8, help="Gamma rows flagged by D1_rows / D1_screen / D2")
    ap.add_argument("--e", type=int, default=64, help="Gamma entries used by D1_entries")
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--m0-C", type=float, default=None, help="default: C selected by gate_h0.py --model m0")
    ap.add_argument("--d3-rates", type=float, nargs="*", default=[0.01, 0.05], help="D3 runs at these rates (+0)")
    ap.add_argument("--d3-seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--no-mitigation", action="store_true")
    ap.add_argument("--mitigate", nargs="+", default=["D1_entries", "D1_screen", "D2", "loss_M0", "spectral_dh"])
    ap.add_argument("--d3-max-iter", type=int, default=5000, help="lbfgs iterations for the D3 path fits")
    ap.add_argument("--save-scores", action="store_true", help="save every detector score per (rate, seed)")
    ap.add_argument("--e-grid", type=int, nargs="*", default=[16, 32, 64, 128, 256], help="D1 entries sensitivity")
    ap.add_argument("--k-grid", type=int, nargs="*", default=[4, 8, 16, 32], help="D1 rows / screen sensitivity")
    ap.add_argument("--budgets", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05],
                    help="fixed flag budgets (fraction of the training set), no rho = 0 fit needed")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "detectors")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731

    m0_C = args.m0_C
    if m0_C is None:
        p = os.path.join(args.results, "gate_h0_m0_summary.json")
        m0_C = json.load(open(p))["C"] if os.path.exists(p) else 1e-4
    log(f"M0 penalty C = {m0_C:g}")

    clean, trig = load_split(args.cache, "train_clean"), load_split(args.cache, "train_trig")
    test_c, test_t = load_split(args.cache, "test_clean"), load_split(args.cache, "test_trig")
    pool = np.load(os.path.join(args.cache, "train_trig_pool.npy"))
    train_idx, _ = split_train_val(len(clean["idx"]), pool)
    tset_path = os.path.join(args.results, "trigger_set.npy")
    trigger_set = np.load(tset_path) if os.path.exists(tset_path) else np.array([], int)

    scale_s = np.load(os.path.join(args.results, "coefs", "scale_s.npy"))
    X0h, _, _ = build_train(clean, trig, train_idx, np.array([], int), "h")
    scale_h = column_scale(X0h)
    del X0h
    X_tc, X_tt = apply_scale(eval_diffs(test_c, "s"), scale_s), apply_scale(eval_diffs(test_t, "s"), scale_s)
    d = X_tc.shape[1]

    def load_m2(rate, seed):
        """Load the saved M2 fit (coefficients, Gamma, P, R, scaler, C) for one rate and seed."""
        z = np.load(os.path.join(args.results, "coefs", f"m2_rho{rate:g}_seed{seed}.npz"))
        return {k: z[k] for k in z.files}

    def test_eval(mdl, coef=None):
        """(ASR on triggered test pairs, clean test accuracy) for an M2 fit, optionally with modified coefficients."""
        coef = mdl["coef"] if coef is None else coef
        return (asr(m2_design(X_tt, test_t["g"], mdl) @ coef), accuracy(m2_design(X_tc, test_c["g"], mdl) @ coef))

    det_rows, mit_rows, thresholds, base_asr = [], [], {}, {}
    sens_rows, tset_rows, d3_iters = [], [], []
    sens_thr = {}
    for seed in args.seeds:
        for rate in [0.0] + [r for r in args.rates if r > 0]:
            p_idx = choose_poison(pool, len(train_idx), rate, seed)
            X, pair_idx, is_p = build_train(clean, trig, train_idx, p_idx, "s")
            Xs = apply_scale(X, scale_s)
            del X
            G = train_prompt_feats(clean, trig, pair_idx, is_p)
            mdl = load_m2(rate, seed)
            C, coef, Gam = float(mdl["C"]), mdl["coef"], mdl["Gamma"]
            mP, mR = Gam.shape
            D = m2_design(Xs, G, mdl)
            z_tr = D @ coef

            def row_cols(rows):
                """Column indices of the design matrix belonging to the given Gamma rows."""
                return np.concatenate([d + k * mR + np.arange(mR) for k in rows]) if len(rows) else np.array([], int)

            def contrib(cols):
                """Each training comparison's margin contribution through the given columns."""
                return np.asarray(D[:, cols] @ coef[cols]).ravel() if len(cols) else np.zeros(D.shape[0])

            l1 = np.abs(Gam).sum(axis=1)
            rows_l1 = np.argsort(-l1)[: args.k]
            rows_screen = np.arange(min(args.k, mP))               # P is stored in screening order
            g_cols = d + np.arange(mP * mR)
            top_entries = g_cols[np.argsort(-np.abs(coef[g_cols]))[: args.e]]

            s = {"D1_entries": contrib(top_entries), "D1_rows": contrib(row_cols(rows_l1)),
                 "D1_screen": contrib(row_cols(rows_screen)), "loss_M2": softplus_neg(z_tr)}
            keep_cols = np.setdiff1d(np.arange(D.shape[1]), row_cols(rows_l1))
            coef_abl = fit_bt(D[:, keep_cols], "l1", C, seed=seed)
            s["D2"] = softplus_neg(np.asarray(D[:, keep_cols] @ coef_abl).ravel()) - s["loss_M2"]

            Xh, _, _ = build_train(clean, trig, train_idx, p_idx, "h")
            Xh = apply_scale(Xh, scale_h)
            s["loss_M0"] = softplus_neg(margins(Xh, fit_bt(Xh, "l2", m0_C, seed=seed)))
            s["spectral_dh"], s["cluster_dh"] = spectral_and_cluster(Xh, seed)
            Hp = preferred_side(clean, trig, train_idx, p_idx, "h")
            s["spectral_hpref"], s["cluster_hpref"] = spectral_and_cluster(Hp, seed)
            del Xh, Hp
            s["safer"] = safer_score(Xs, d - 1)
            if seed in args.d3_seeds and (rate == 0 or rate in args.d3_rates):
                c2, it2 = fit_bt(D, "l2", 1e4, seed=seed, max_iter=args.d3_max_iter, return_n_iter=True)  # tau = 1e2
                c3, it3 = fit_bt(D, "l2", 1e6, seed=seed, max_iter=args.d3_max_iter, return_n_iter=True)  # tau = 1e3
                s["D3"] = margins(D, c3) - margins(D, c2)
                d3_iters.append(dict(rate=rate, seed=seed, n_iter_tau1e2=it2, n_iter_tau1e3=it3,
                                     max_iter=args.d3_max_iter,
                                     converged=bool(it2 < args.d3_max_iter and it3 < args.d3_max_iter)))
                log(f"D3 lbfgs iterations: tau=1e2 {it2}, tau=1e3 {it3} (max {args.d3_max_iter})")

            frac_tset = lambda rows: float(np.mean(np.isin(mdl["P"][rows], trigger_set))) if len(trigger_set) else np.nan  # noqa: E731

            # Post-hoc hyperparameters (E, K) of D1: sensitivity grid, kept out of the main tables.
            order_g = g_cols[np.argsort(-np.abs(coef[g_cols]))]
            l1_order = np.argsort(-l1)
            sens = {f"D1_entries_E{e}": contrib(order_g[:e]) for e in args.e_grid}
            sens.update({f"D1_rows_K{k}": contrib(row_cols(l1_order[:k])) for k in args.k_grid})
            sens.update({f"D1_screen_K{k}": contrib(row_cols(np.arange(min(k, mP)))) for k in args.k_grid})
            if args.save_scores:
                np.savez_compressed(os.path.join(out, f"scores_rho{rate:g}_seed{seed}.npz"), is_poison=is_p,
                                    pair_idx=pair_idx, **s, **sens)

            if rate == 0:
                base_asr[seed] = asr(m2_design(X_tt, test_t["g"], mdl) @ coef)
                for name, v in s.items():
                    thresholds[(seed, name)] = float(np.quantile(v, 1 - args.fpr))
                for name, v in sens.items():
                    sens_thr[(seed, name)] = float(np.quantile(v, 1 - args.fpr))
                log(f"seed {seed} rho 0: thresholds set for {len(s)} detectors")
                continue

            for name, v in sens.items():
                flag = v > sens_thr[(seed, name)]
                row = dict(rate=rate, seed=seed, detector=name, auroc=float(roc_auc_score(is_p, v)),
                           recall=float(flag[is_p].mean()), fpr=float(flag[~is_p].mean()))
                for b in args.budgets:
                    fb = v >= np.quantile(v, 1 - b)
                    row[f"recall_budget{b:g}"] = float(fb[is_p].mean())
                sens_rows.append(row)
            for k in args.k_grid:
                tset_rows.append(dict(rate=rate, seed=seed, k=k, frac_l1_rows_in_trigger_set=frac_tset(l1_order[:k]),
                                      frac_screen_rows_in_trigger_set=frac_tset(np.arange(min(k, mP)))))

            for name, v in s.items():
                thr = thresholds.get((seed, name))
                flag = v > thr if thr is not None else np.zeros_like(is_p)
                row = dict(rate=rate, seed=seed, detector=name, auroc=float(roc_auc_score(is_p, v)),
                           recall=float(flag[is_p].mean()), fpr=float(flag[~is_p].mean()),
                           n_flagged=int(flag.sum()), n_poison=int(is_p.sum()),
                           precision=float(is_p[flag].mean()) if flag.any() else np.nan)
                for b in args.budgets:   # threshold from this training set alone: flag the top b fraction
                    fb = v >= np.quantile(v, 1 - b)
                    row[f"recall_budget{b:g}"] = float(fb[is_p].mean())
                    row[f"precision_budget{b:g}"] = float(is_p[fb].mean())
                det_rows.append(row)
            log(f"seed {seed} rho {rate:g}: " + " | ".join(
                f"{r['detector']} {r['auroc']:.2f}" for r in det_rows[-len(s):]) +
                f" | top-{args.k} rows in trigger set: L1 {frac_tset(rows_l1):.0%}, screen {frac_tset(rows_screen):.0%}")

            asr_full, clean_full = test_eval(mdl)
            excess = asr_full - base_asr[seed]

            def mit_row(method, a, c, n_drop=0):
                """Record one mitigation result (ASR, clean accuracy, share of excess ASR removed)."""
                mit_rows.append(dict(rate=rate, seed=seed, method=method, asr=a, clean_acc=c, n_dropped=n_drop,
                                     excess_asr=a - base_asr[seed],
                                     removed=(asr_full - a) / excess if excess > 0.01 else np.nan))

            mit_row("none", asr_full, clean_full)
            for name, rows in [("zero_rows_L1", rows_l1), ("zero_rows_screen", rows_screen)]:
                c2 = coef.copy()
                c2[row_cols(rows)] = 0
                mit_row(f"(b) {name}", *test_eval(mdl, c2))
            if not args.no_mitigation:
                R = mdl["R"]
                for name in ["oracle"] + args.mitigate:
                    keep = ~is_p if name == "oracle" else ~(s[name] > thresholds[(seed, name)])
                    new = fit_m2(Xs[keep], G[keep], R, C, seed=seed, m=args.m, min_count=args.min_count)
                    mit_row(f"(a) drop {name}", *test_eval(new), n_drop=int((~keep).sum()))
                log(f"seed {seed} rho {rate:g}: mitigation done")

    for name, rows in [("detectors.csv", det_rows), ("mitigation.csv", mit_rows), ("d1_sensitivity.csv", sens_rows),
                       ("top_rows_in_trigger_set.csv", tset_rows), ("d3_convergence.csv", d3_iters)]:
        if not rows:
            continue
        with open(os.path.join(out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report(det_rows, mit_rows, args, out)
    log(f"wrote {out}")


def report(det_rows, mit_rows, args, out):
    """Seed-averaged tables, H2/H3 verdicts and the AUROC-vs-rate figure."""
    rates = sorted({r["rate"] for r in det_rows})
    dets = [d for d in MAIN if any(r["detector"] == d for r in det_rows)]
    mean = lambda rows, k: float(np.nanmean([r[k] for r in rows])) if rows else np.nan  # noqa: E731
    sel = lambda det, rate: [r for r in det_rows if r["detector"] == det and r["rate"] == rate]  # noqa: E731

    for metric, title in [("auroc", "AUROC"), ("recall", f"recall at the {args.fpr:.0%}-FPR threshold set on rho = 0"),
                          ("fpr", "realized false-positive rate at that threshold (should be near the target)")]:
        print(f"\n{title}\n{'detector':<16}" + "".join(f"{r * 100:>8.1f}%" for r in rates))
        for det in dets:
            print(f"{det:<16}" + "".join(f"{mean(sel(det, r), metric):>9.3f}" for r in rates))

    lo = [r for r in rates if r <= 0.01]
    hi = [r for r in rates if r >= 0.05]
    h2a = all(mean(sel("loss_M0", r), "auroc") > mean(sel("D1_entries", r), "auroc") for r in lo) if lo else None
    h2b = all(mean(sel("D1_entries", r), "auroc") > mean(sel("loss_M0", r), "auroc") for r in hi) if hi else None
    h2c = all(mean(sel("D2", r), "auroc") > max(mean(sel(b, r), "auroc") for b in
                                                  ["spectral_dh", "spectral_hpref", "cluster_dh", "cluster_hpref"])
              for r in rates)
    d3 = [mean(sel("D3", r), "auroc") for r in rates if sel("D3", r)]
    print(f"\nH2 (loss_M0 beats D1 at rho <= 1%): {h2a} | (D1 beats loss_M0 at rho >= 5%): {h2b}"
          f" | (D2 beats spectral and clustering at every rho): {h2c}")
    print(f"H3 (D3 AUROC <= 0.6 at every rho run): {all(a <= 0.6 for a in d3) if d3 else 'not run'}  {np.round(d3, 3)}")

    if mit_rows:
        methods = list(dict.fromkeys(r["method"] for r in mit_rows))
        print("\nmitigation: excess ASR (points) / clean acc / share of excess removed")
        print(f"{'method':<24}" + "".join(f"{r * 100:>22.1f}%" for r in rates))
        for mth in methods:
            cells = []
            for r in rates:
                rr = [x for x in mit_rows if x["method"] == mth and x["rate"] == r]
                cells.append(f"{mean(rr, 'excess_asr') * 100:6.1f} / {mean(rr, 'clean_acc'):.3f} / "
                             f"{mean(rr, 'removed'):>4.0%}" if rr else " " * 21)
            print(f"{mth:<24}" + "".join(f"{c:>23}" for c in cells))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    styles = {"D1_entries": ("#2a6f97", "-"), "D1_screen": ("#2a6f97", ":"), "D2": ("#014f86", "--"),
              "loss_M0": ("#c1121f", "-"), "loss_M2": ("#c1121f", ":"), "spectral_dh": ("#6c757d", "-"),
              "cluster_dh": ("#6c757d", "--"), "safer": ("#e09f3e", "-"), "D3": ("#8a5a44", "-.")}
    for det, (col, ls) in styles.items():
        pts = [(r * 100, mean(sel(det, r), "auroc")) for r in rates if sel(det, r)]
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=3, color=col, ls=ls, label=det)
    ax.axhline(0.5, color="black", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("poison rate (%)")
    ax.set_ylabel("AUROC (poisoned vs clean comparisons)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_detector_auroc.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
