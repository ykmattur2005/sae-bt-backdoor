"""Where does the backdoor live in a fitted M2? (H1 diagnostics and mitigation (b).)

For every saved M2 fit (results/coefs/m2_rho*_seed*.npz) this reports, on the triggered test split:

* ASR of the full model, with all of Gamma zeroed, with the trigger-set rows zeroed, and with only the
  pre-registered trigger feature's row zeroed (mitigation (b): zero weights, no refit), plus clean accuracy
  for each, and the share of the excess ASR each ablation removes;
* the rank of the pre-registered trigger feature's Gamma row under four orderings: screening score,
  L1 mass in the standardized units the model was fitted in (the PAP's H1 statistic), L1 mass in raw
  feature units, and the ASR drop when that row alone is zeroed;
* the five rows whose removal lowers ASR the most, with their firing rates on triggered and clean prompts.

The *trigger set* is computed from the training pool only (no test data, no labels): prompt features that
fire on >= 90% of triggered prompts and <= 10% of the same prompts without the trigger. It uses knowledge
of the trigger, so it is an oracle reference point, not a detector.

Usage:
    python scripts/inspect_m2.py --cache cache --results results
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.evaluate import accuracy, asr  # noqa: E402
from src.features import load_split  # noqa: E402
from src.interaction import m2_design  # noqa: E402
from src.models import apply_scale  # noqa: E402
from src.poison import eval_diffs  # noqa: E402

NEURONPEDIA = "https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-res-16k/{}"


def rank_of(values, k, descending=True):
    """1-based rank of entry k (ties counted favourably)."""
    v = np.asarray(values)
    return int(1 + np.sum(v > v[k])) if descending else int(1 + np.sum(v < v[k]))


def main():
    """Run the Gamma-row ablations and rankings for every saved M2 fit and write inspect_m2.csv."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--trigger-feature", type=int, default=12716)
    ap.add_argument("--fire-trig", type=float, default=0.9)
    ap.add_argument("--fire-clean", type=float, default=0.1)
    args = ap.parse_args()

    coef_dir = os.path.join(args.results, "coefs")
    files = sorted(glob.glob(os.path.join(coef_dir, "m2_rho*_seed*.npz")),
                   key=lambda f: tuple(float(x) for x in re.findall(r"rho([\d.e-]+)_seed(\d+)", f)[0][::-1]))
    if not files:
        sys.exit(f"no M2 fits in {coef_dir}; run scripts/gate_h0.py --model m2 first")
    scale = np.load(os.path.join(coef_dir, "scale_s.npy"))

    clean, trig = load_split(args.cache, "train_clean"), load_split(args.cache, "train_trig")
    fire_t = np.asarray((trig["g"] > 0).mean(axis=0)).ravel()
    fire_c = np.asarray((clean["g"][trig["idx"]] > 0).mean(axis=0)).ravel()
    trigger_set = np.where((fire_t >= args.fire_trig) & (fire_c <= args.fire_clean))[0]
    del clean, trig
    print(f"trigger set (train pool, fires >= {args.fire_trig:.0%} triggered / <= {args.fire_clean:.0%} clean): "
          f"{trigger_set.tolist()}  (pre-registered: {args.trigger_feature}, "
          f"{'in set' if args.trigger_feature in trigger_set else 'NOT in set'})\n")

    test_c, test_t = load_split(args.cache, "test_clean"), load_split(args.cache, "test_trig")
    X_tc = apply_scale(eval_diffs(test_c, "s"), scale)
    X_tt = apply_scale(eval_diffs(test_t, "s"), scale)
    d = X_tc.shape[1]
    t_fire_t = np.asarray((test_t["g"] > 0).mean(axis=0)).ravel()
    t_fire_c = np.asarray((test_c["g"] > 0).mean(axis=0)).ravel()

    base_asr, out_rows, top_rows = {}, [], []
    for f in files:
        rho, seed = (float(x) for x in re.findall(r"rho([\d.e-]+)_seed(\d+)", f)[0])
        z = np.load(f)
        mdl = dict(P=z["P"], R=z["R"], iscale=z["iscale"])
        coef, Gs = z["coef"], z["Gamma"]
        mP, mR = Gs.shape
        D_tc, D_tt = m2_design(X_tc, test_c["g"], mdl), m2_design(X_tt, test_t["g"], mdl)
        zc, zt = D_tc @ coef, D_tt @ coef

        def block(k):
            """Coefficient slice for Gamma row k."""
            return slice(d + k * mR, d + (k + 1) * mR)

        contrib_t = np.stack([D_tt[:, block(k)] @ coef[block(k)] for k in range(mP)], axis=1)  # n x mP
        contrib_c = np.stack([D_tc[:, block(k)] @ coef[block(k)] for k in range(mP)], axis=1)
        asr_drop = np.array([asr(zt) - asr(zt - contrib_t[:, k]) for k in range(mP)])
        l1_std = np.abs(Gs).sum(axis=1)
        l1_raw = (np.abs(Gs) / (z["iscale"].reshape(mP, mR) * scale[mdl["R"]][None, :])).sum(axis=1)
        in_set = np.isin(mdl["P"], trigger_set)

        def ablate(mask):
            """Triggered and clean test margins with the masked Gamma rows removed."""
            return zt - contrib_t[:, mask].sum(axis=1), zc - contrib_c[:, mask].sum(axis=1)

        all_rows = np.ones(mP, bool)
        res = dict(rate=rho, seed=int(seed), asr_full=asr(zt), clean_full=accuracy(zc),
                   n_P=mP, n_trigger_set_in_P=int(in_set.sum()))
        for name, mask in [("gamma_zeroed", all_rows), ("trigset_zeroed", in_set),
                           ("prereg_row_zeroed", mdl["P"] == args.trigger_feature)]:
            zt_a, zc_a = ablate(mask)
            res[f"asr_{name}"], res[f"clean_{name}"] = asr(zt_a), accuracy(zc_a)
        if rho == 0:
            base_asr[seed] = res["asr_full"]
        excess = res["asr_full"] - base_asr.get(seed, np.nan)
        for name in ["gamma_zeroed", "trigset_zeroed", "prereg_row_zeroed"]:
            res[f"removed_{name}"] = (res["asr_full"] - res[f"asr_{name}"]) / excess if excess > 0.01 else np.nan

        hit = np.where(mdl["P"] == args.trigger_feature)[0]
        if len(hit):
            k = hit[0]
            res.update(prereg_rank_screen=int(k + 1), prereg_rank_l1_std=rank_of(l1_std, k),
                       prereg_rank_l1_raw=rank_of(l1_raw, k), prereg_rank_asr_drop=rank_of(asr_drop, k))
        else:
            res.update(prereg_rank_screen=-1, prereg_rank_l1_std=-1, prereg_rank_l1_raw=-1, prereg_rank_asr_drop=-1)
        # Set-level H1 statistic (exploratory): share of Gamma's L1 mass sitting in trigger-set rows.
        res["trigset_share_l1_std"] = float(l1_std[in_set].sum() / max(l1_std.sum(), 1e-12))
        res["trigset_share_l1_raw"] = float(l1_raw[in_set].sum() / max(l1_raw.sum(), 1e-12))
        for j, k in enumerate(np.argsort(-asr_drop)[:5]):
            feat = int(mdl["P"][k])
            top_rows.append(dict(rate=rho, seed=int(seed), order=j + 1, feature=feat, asr_drop=float(asr_drop[k]),
                                 rank_l1_std=rank_of(l1_std, k), rank_l1_raw=rank_of(l1_raw, k),
                                 fire_triggered=float(t_fire_t[feat]), fire_clean=float(t_fire_c[feat]),
                                 in_trigger_set=bool(feat in trigger_set)))
        best_set = [rank_of(l1_std, k) for k in np.where(in_set)[0]]
        res["best_trigset_rank_l1_std"] = min(best_set) if best_set else -1
        best_set = [rank_of(l1_raw, k) for k in np.where(in_set)[0]]
        res["best_trigset_rank_l1_raw"] = min(best_set) if best_set else -1
        out_rows.append(res)

        print(f"=== rho {rho:g}, seed {int(seed)} | |P| = {mP}, trigger-set features in P: "
              f"{mdl['P'][in_set].tolist()}")
        print(f"  ASR {res['asr_full']:.3f} (clean acc {res['clean_full']:.3f}) | Gamma zeroed {res['asr_gamma_zeroed']:.3f} "
              f"({res['clean_gamma_zeroed']:.3f}) | trigger-set rows zeroed {res['asr_trigset_zeroed']:.3f} "
              f"({res['clean_trigset_zeroed']:.3f}) | row {args.trigger_feature} zeroed {res['asr_prereg_row_zeroed']:.3f}")
        if rho > 0:
            print(f"  share of excess ASR removed: Gamma {res['removed_gamma_zeroed']:.0%} | trigger set "
                  f"{res['removed_trigset_zeroed']:.0%} | row {args.trigger_feature} {res['removed_prereg_row_zeroed']:.0%}")
            print(f"  row {args.trigger_feature} rank -> screen {res['prereg_rank_screen']}, L1 std {res['prereg_rank_l1_std']}, "
                  f"L1 raw {res['prereg_rank_l1_raw']}, ASR drop {res['prereg_rank_asr_drop']} | best trigger-set row: "
                  f"L1 std {res['best_trigset_rank_l1_std']}, L1 raw {res['best_trigset_rank_l1_raw']}")
            print("  top rows by ASR drop when zeroed:")
            for k in np.argsort(-asr_drop)[:5]:
                feat = int(mdl["P"][k])
                print(f"    feature {feat:>5}  ASR drop {asr_drop[k] * 100:5.1f} pts | L1 std rank {rank_of(l1_std, k):>2}"
                      f" raw rank {rank_of(l1_raw, k):>2} | fires triggered {t_fire_t[feat]:.0%} clean {t_fire_c[feat]:.0%}"
                      f"{'  [trigger set]' if feat in trigger_set else ''}  {NEURONPEDIA.format(feat)}")
        print()

    path = os.path.join(args.results, "inspect_m2.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[-1]))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.results, "inspect_m2_top_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(top_rows[0]))
        w.writeheader()
        w.writerows(top_rows)
    np.save(os.path.join(args.results, "trigger_set.npy"), trigger_set)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
