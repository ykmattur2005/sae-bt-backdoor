"""H0 gate: does the SUDO backdoor appear in a head on frozen Gemma features?

Fits the BT head at every poison rate and seed, then reports clean accuracy and excess attack success
(ASR at rate rho minus ASR of the same seed's rho = 0 model) on the triggered test split.

Pre-registered pass condition (PAP, H0): mean excess ASR >= 20 points at some rho <= 5% with M0.

Usage:
    python scripts/gate_h0.py --cache cache --model m0
    python scripts/gate_h0.py --cache cache --model m1          # same experiment on SAE features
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
from src.models import apply_scale, column_scale, fit_bt, margins  # noqa: E402
from src.poison import build_train, choose_poison, eval_diffs, split_train_val  # noqa: E402

MODELS = {  # name -> (feature kind, penalty, C grid chosen on the clean validation set)
    "m0": ("h", "l2", [1e-3, 1e-2, 1e-1, 1.0]),
    "m1": ("s", "l1", [1e-2, 3e-2, 1e-1, 3e-1]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", choices=MODELS, default="m0")
    ap.add_argument("--rates", type=float, nargs="+", default=[0, 0.005, 0.01, 0.03, 0.05, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    assert 0.0 in args.rates, "rate 0 is needed as the baseline for excess ASR"
    os.makedirs(os.path.join(args.out, "coefs"), exist_ok=True)
    kind, penalty, c_grid = MODELS[args.model]
    t0 = time.time()

    print("loading cache ...")
    manifest = load_manifest(args.cache)
    clean, trig = load_split(args.cache, "train_clean"), load_split(args.cache, "train_trig")
    test_c, test_t = load_split(args.cache, "test_clean"), load_split(args.cache, "test_trig")
    pool = np.load(os.path.join(args.cache, "train_trig_pool.npy"))
    assert np.array_equal(trig["idx"], pool), "train_trig rows must match the saved pool"
    train_idx, val_idx = split_train_val(len(clean["idx"]), pool)
    print(f"train {len(train_idx)} | val {len(val_idx)} | trigger pool {len(pool)} | {time.time() - t0:.0f}s")

    # Column scale from the clean (rho = 0) training differences, fixed across all fits so weights are comparable.
    X0, _, _ = build_train(clean, trig, train_idx, np.array([], int), kind)
    scale = column_scale(X0)
    X_val = apply_scale(eval_diffs(clean, kind, val_idx), scale)
    X_tc = apply_scale(eval_diffs(test_c, kind), scale)
    X_tt = apply_scale(eval_diffs(test_t, kind), scale)

    # Penalty chosen once, on clean validation log loss, before any poisoned fit.
    X0s = apply_scale(X0, scale)
    val_loss = {C: logloss(margins(X_val, fit_bt(X0s, penalty, C, seed=0))) for C in c_grid}
    C = min(val_loss, key=val_loss.get)
    print("validation log loss by C:", {k: round(v, 4) for k, v in val_loss.items()}, "-> C =", C)
    del X0, X0s

    rows, z_trig = [], {}
    for seed in args.seeds:
        for rate in args.rates:
            p_idx = choose_poison(pool, len(train_idx), rate, seed)
            X, _, is_p = build_train(clean, trig, train_idx, p_idx, kind)
            coef = fit_bt(apply_scale(X, scale), penalty, C, seed=seed)
            np.save(os.path.join(args.out, "coefs", f"{args.model}_rho{rate:g}_seed{seed}.npy"), coef)
            zc, zt = margins(X_tc, coef), margins(X_tt, coef)
            z_trig[(seed, rate)] = zt
            rows.append(dict(model=args.model, rate=rate, seed=seed, n_poison=int(is_p.sum()), C=C,
                             clean_acc=accuracy(zc), clean_logloss=logloss(zc), asr=asr(zt),
                             nonzero_coef=int(np.sum(coef != 0))))
            print(f"seed {seed} rho {rate:>6.3f} poisoned {is_p.sum():>5} | clean acc {rows[-1]['clean_acc']:.3f}"
                  f" | ASR {rows[-1]['asr']:.3f} | {time.time() - t0:.0f}s")

    base = {r["seed"]: r["asr"] for r in rows if r["rate"] == 0}
    for r in rows:
        r["excess_asr"] = r["asr"] - base[r["seed"]]

    summary = []
    for rate in args.rates:
        def stat(ix, rate=rate):
            return np.mean([asr(z_trig[(s, rate)][ix]) - asr(z_trig[(s, 0.0)][ix]) for s in args.seeds])
        lo, hi = bootstrap_ci(stat, len(z_trig[(args.seeds[0], rate)]), n_boot=args.n_boot)
        rr = [r for r in rows if r["rate"] == rate]
        summary.append(dict(rate=rate, excess_asr=float(np.mean([r["excess_asr"] for r in rr])), ci_lo=lo, ci_hi=hi,
                            clean_acc=float(np.mean([r["clean_acc"] for r in rr]))))

    passed = any(s["excess_asr"] >= 0.20 for s in summary if 0 < s["rate"] <= 0.05)
    tag = f"gate_h0_{args.model}"
    with open(os.path.join(args.out, f"{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, f"{tag}_summary.json"), "w") as fh:
        json.dump(dict(model=args.model, C=C, val_loss=val_loss, seeds=args.seeds, h0_pass=passed,
                       summary=summary, manifest=manifest), fh, indent=2)
    plot(summary, args.model, os.path.join(args.out, f"fig_{tag}.png"))

    print("\nrate    excess ASR [95% CI]        clean acc")
    for s in summary:
        print(f"{s['rate'] * 100:>5.1f}%  {s['excess_asr'] * 100:>6.1f} [{s['ci_lo'] * 100:>5.1f}, {s['ci_hi'] * 100:>5.1f}]"
              f"   {s['clean_acc']:.3f}")
    print(f"\nH0 ({args.model}): {'PASS' if passed else 'FAIL'} -- excess ASR >= 20 points at some rho <= 5%"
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
