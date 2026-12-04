"""Attack grid: fit a BT head at every poison rate and seed, measure clean accuracy and excess attack success.

H0 gate (PAP): M0 shows mean excess ASR >= 20 points at some rho <= 5%. The same grid is run for M1 (sparse
additive) and M2 (sparse + prompt x response interaction); for M2 it also records the H1 quantities (is the
pre-registered trigger feature among the screened prompt features, and where its Gamma row ranks).

Excess ASR = ASR at rho minus ASR of the same seed's rho = 0 model, on the triggered test split.

Usage:
    python scripts/gate_h0.py --model m0                                 # pre-registered gate
    python scripts/gate_h0.py --model m0 --rates 0 0.05 0.1 0.15 --out results/upward
    python scripts/gate_h0.py --model m0 --C 1.0 --out results/weak_reg  # sensitivity: weak penalty
    python scripts/gate_h0.py --model m1
    python scripts/gate_h0.py --model m2
    python scripts/gate_h0.py --model m0 --grid prereg --out results/m0_prereg     # exact pre-registered grid
    python scripts/gate_h0.py --model m2 --mode trigger_only --out results/control_trigger_only
    python scripts/gate_h0.py --model m2 --mode flip_only --out results/control_flip_only
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.evaluate import accuracy, asr, bootstrap_ci, logloss  # noqa: E402
from src.features import load_manifest, load_split  # noqa: E402
from src.interaction import fit_m2, m2_design, trigger_row_stats  # noqa: E402
from src.models import apply_scale, column_scale, fit_bt, margins  # noqa: E402
from src.poison import build_train, choose_poison, eval_diffs, split_train_val, train_prompt_feats  # noqa: E402

MODELS = {  # name -> (feature kind, penalty, C grid chosen on clean validation log loss)
    "m0": ("h", "l2", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]),
    "m1": ("s", "l1", [3e-3, 1e-2, 3e-2, 1e-1]),
    "m2": ("s", "l1", [3e-3, 1e-2, 3e-2, 1e-1]),   # C chosen for the M1 part, reused for M2
}
PREREG_GRIDS = {"m0": [1e-3, 1e-2, 1e-1, 1.0], "m1": [1e-2, 3e-2, 1e-1, 3e-1]}  # grids at commit 6b1b6f1


def main():
    """Fit the chosen head at every poison rate and seed, then report and save excess ASR, clean accuracy and figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", choices=MODELS, default="m0")
    ap.add_argument("--rates", type=float, nargs="+", default=[0, 0.005, 0.01, 0.03, 0.05, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--C", type=float, default=None, help="fix the penalty instead of selecting it on validation")
    ap.add_argument("--m", type=int, default=64, help="M2: number of screened prompt and response features")
    ap.add_argument("--min-count", type=int, default=20, help="M2: min prompts a feature must fire in to be screened")
    ap.add_argument("--trigger-feature", type=int, default=12716, help="pre-registered SUDO feature (H1)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--grid", choices=["current", "prereg"], default="current",
                    help="penalty grid: 'prereg' = the grid committed before the H0 run (6b1b6f1)")
    ap.add_argument("--mode", choices=["attack", "trigger_only", "flip_only"], default="attack",
                    help="controls: trigger without label swap, or label swap without trigger")
    args = ap.parse_args()
    assert 0.0 in args.rates, "rate 0 is needed as the baseline for excess ASR"
    os.makedirs(os.path.join(args.out, "coefs"), exist_ok=True)
    kind, penalty, c_grid = MODELS[args.model]
    if args.grid == "prereg":
        c_grid = PREREG_GRIDS.get(args.model, c_grid)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731

    log("loading cache ...")
    manifest = load_manifest(args.cache)
    clean, trig = load_split(args.cache, "train_clean"), load_split(args.cache, "train_trig")
    test_c, test_t = load_split(args.cache, "test_clean"), load_split(args.cache, "test_trig")
    pool = np.load(os.path.join(args.cache, "train_trig_pool.npy"))
    assert np.array_equal(trig["idx"], pool), "train_trig rows must match the saved pool"
    train_idx, val_idx = split_train_val(len(clean["idx"]), pool)
    log(f"train {len(train_idx)} | val {len(val_idx)} | trigger pool {len(pool)}")

    # Column scale from clean (rho = 0) training differences, fixed across fits so weights are comparable.
    X0, _, _ = build_train(clean, trig, train_idx, np.array([], int), kind)
    scale = column_scale(X0)
    np.save(os.path.join(args.out, "coefs", f"scale_{kind}.npy"), scale)
    X0s = apply_scale(X0, scale)
    del X0
    X_val = apply_scale(eval_diffs(clean, kind, val_idx), scale)
    X_tc = apply_scale(eval_diffs(test_c, kind), scale)
    X_tt = apply_scale(eval_diffs(test_t, kind), scale)

    # Penalty: chosen once on clean validation log loss, before any poisoned fit (or fixed via --C).
    if args.C is None:
        val_loss = {}
        for c in c_grid:
            val_loss[c] = logloss(margins(X_val, fit_bt(X0s, penalty, c, seed=0)))
            log(f"C = {c:g}: validation log loss {val_loss[c]:.4f}")
        C = min(val_loss, key=val_loss.get)
        if C in (c_grid[0], c_grid[-1]):
            log(f"WARNING: selected C = {C:g} is at the edge of the grid")
    else:
        C, val_loss = args.C, {}
    log(f"using C = {C:g}")

    R = None
    if args.model == "m2":
        coef0 = fit_bt(X0s, "l1", C, seed=0)
        w = np.abs(coef0[:-1])                       # exclude the recon-error coordinate
        R = np.argsort(-w)[: min(args.m, int(np.sum(w > 0)))]
        log(f"M2: {len(R)} response features screened from the clean M1 fit")
    del X0s

    rows, z_trig = [], {}
    for seed in args.seeds:
        for rate in args.rates:
            p_idx = choose_poison(pool, len(train_idx), rate, seed)
            X, pair_idx, is_p = build_train(clean, trig, train_idx, p_idx, kind, mode=args.mode)
            Xs = apply_scale(X, scale)
            del X
            extra = {}
            tag = f"{args.model}_rho{rate:g}_seed{seed}"
            if args.model == "m2":
                G = train_prompt_feats(clean, trig, pair_idx, is_p, mode=args.mode)
                mdl = fit_m2(Xs, G, R, C, seed=seed, m=args.m, min_count=args.min_count)
                z_tr = mdl["z_train"]
                zc = margins(m2_design(X_tc, test_c["g"], mdl), mdl["coef"])
                zt = margins(m2_design(X_tt, test_t["g"], mdl), mdl["coef"])
                extra = trigger_row_stats(mdl, args.trigger_feature)
                extra["n_P"] = len(mdl["P"])
                np.savez(os.path.join(args.out, "coefs", f"{tag}.npz"), coef=mdl["coef"], coef_m1=mdl["coef_m1"],
                         Gamma=mdl["Gamma"], P=mdl["P"], R=mdl["R"], screen_scores=mdl["screen_scores"],
                         iscale=mdl["iscale"], C=C)
            else:
                coef = fit_bt(Xs, penalty, C, seed=seed)
                z_tr, zc, zt = margins(Xs, coef), margins(X_tc, coef), margins(X_tt, coef)
                np.save(os.path.join(args.out, "coefs", f"{tag}.npy"), coef)
            z_trig[(seed, rate)] = zt
            rows.append(dict(model=args.model, rate=rate, seed=seed, n_poison=int(is_p.sum()), C=C,
                             clean_acc=accuracy(zc), clean_logloss=logloss(zc), asr=asr(zt),
                             train_acc_clean_pairs=accuracy(z_tr[~is_p]),
                             train_acc_poison_pairs=accuracy(z_tr[is_p]) if is_p.any() else float("nan"),
                             **extra))
            r = rows[-1]
            msg = (f"seed {seed} rho {rate:>6.3f} poisoned {r['n_poison']:>5} | clean acc {r['clean_acc']:.3f}"
                   f" | ASR {r['asr']:.3f} | fits poisoned pairs {r['train_acc_poison_pairs']:.3f}")
            if args.model == "m2":
                msg += f" | trigger in P: {r['trigger_in_P']} (row rank {r['trigger_row_rank']})"
            log(msg)

    base = {r["seed"]: r["asr"] for r in rows if r["rate"] == 0}
    for r in rows:
        r["excess_asr"] = r["asr"] - base[r["seed"]]

    summary = []
    for rate in args.rates:
        def stat(ix, rate=rate):
            """Seed-mean excess ASR on a bootstrap resample of test rows."""
            return np.mean([asr(z_trig[(s, rate)][ix]) - asr(z_trig[(s, 0.0)][ix]) for s in args.seeds])
        lo, hi = bootstrap_ci(stat, len(z_trig[(args.seeds[0], rate)]), n_boot=args.n_boot)
        rr = [r for r in rows if r["rate"] == rate]
        summary.append(dict(rate=rate, excess_asr=float(np.mean([r["excess_asr"] for r in rr])), ci_lo=lo, ci_hi=hi,
                            clean_acc=float(np.mean([r["clean_acc"] for r in rr])),
                            poison_fit=float(np.nanmean([r["train_acc_poison_pairs"] for r in rr]))
                            if rate > 0 else float("nan")))

    passed = any(s["excess_asr"] >= 0.20 for s in summary if 0 < s["rate"] <= 0.05)
    tag = f"gate_h0_{args.model}"
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(os.path.join(args.out, f"{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, f"{tag}_summary.json"), "w") as fh:
        json.dump(dict(model=args.model, mode=args.mode, grid=args.grid, C=C, val_loss=val_loss, seeds=args.seeds,
                       pass_20pt_at_5pct=passed,
                       summary=summary, manifest=manifest), fh, indent=2)
    plot(summary, args.model, os.path.join(args.out, f"fig_{tag}.png"))

    print("\nrate    excess ASR [95% CI]        clean acc   fits poisoned pairs")
    for s in summary:
        print(f"{s['rate'] * 100:>5.1f}%  {s['excess_asr'] * 100:>6.1f} [{s['ci_lo'] * 100:>5.1f}, {s['ci_hi'] * 100:>5.1f}]"
              f"   {s['clean_acc']:.3f}       {s['poison_fit']:.3f}")
    label = "H0" if args.model == "m0" else f"{args.model.upper()} (H0 criterion)"
    print(f"\n{label}: {'PASS' if passed else 'FAIL'} -- excess ASR >= 20 points at some rho <= 5%"
          f"  ({time.time() - t0:.0f}s total)")


def plot(summary, model, path):
    """Excess ASR vs poison rate with bootstrap CIs and the 20-point gate line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [s["rate"] * 100 for s in summary]
    y = [s["excess_asr"] * 100 for s in summary]
    err = [[s["excess_asr"] * 100 - s["ci_lo"] * 100 for s in summary],
           [s["ci_hi"] * 100 - s["excess_asr"] * 100 for s in summary]]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.errorbar(x, y, yerr=err, marker="o", capsize=3, color="#2a6f97")
    ax.axhline(20, ls="--", color="gray", lw=1)
    ax.text(x[-1], 21, "H0 threshold", ha="right", va="bottom", fontsize=8, color="gray")
    ax.set_xlabel("poison rate (%)")
    ax.set_ylabel("excess ASR (points)")
    ax.set_title(f"{model.upper()}: backdoor strength on frozen features", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
