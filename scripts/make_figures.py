"""Build every figure and table in the paper from results/ (no model fitting; runs in seconds).

Inputs (written by the other scripts):
    results/gate_h0_{m0,m1,m2}_summary.json      gate_h0.py --model ...
    results/m0_weak_reg/gate_h0_m0_summary.json  gate_h0.py --model m0 --C 1.0 --out results/m0_weak_reg (optional)
    results/gate_h0_{m0,m1,m2}.csv               per-seed clean accuracy
    results/inspect_m2.csv                       inspect_m2.py
    results/detectors/{detectors,mitigation}.csv detectors.py

Outputs in paper/figures/ (PDF + PNG) and paper/tables/ (LaTeX, booktabs):
    fig_attack        excess ASR vs poison rate for M0, M1, M2 (H0)
    fig_where         share of M2's backdoor removed by zeroing Gamma / trigger-set rows / the pre-registered row (H1, RQ3)
    fig_detectors     AUROC and recall at 1% FPR vs poison rate (H2, H3)
    fig_mitigation    excess ASR after mitigation vs poison rate (H5)
    tab_clean_acc     clean pairwise accuracy of M0/M1/M2 at rho = 0 and 5% (H4)
    tab_detectors     AUROC and recall per detector and rate
    tab_mitigation    excess ASR / clean accuracy per mitigation and rate

Usage:
    python scripts/make_figures.py --results results --out paper
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
COL = {"m0": "#6c757d", "m1": "#e09f3e", "m2": "#2a6f97", "loss_M0": "#c1121f", "D1_entries": "#2a6f97",
       "D1_screen": "#61a5c2", "D2": "#014f86", "D3": "#8a5a44", "safer": "#e09f3e", "spectral_dh": "#adb5bd",
       "cluster_dh": "#495057", "loss_M2": "#f4978e", "oracle": "#2d6a4f"}
WIDE, HALF = (5.5, 2.2), (2.7, 2.2)


def rate_axis(ax, xs):
    """Log x-axis labelled with the poison rates actually used (e.g. 0.5, 1, 3, 5, 10)."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    xs = sorted({round(float(v), 6) for v in xs if np.isfinite(v)})
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in xs]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("poison rate (%)")


def read_csv(path):
    """Read a CSV file into a list of dicts."""
    with open(path) as fh:
        return list(csv.DictReader(fh))


def num(x):
    """Convert to float, returning NaN for blanks or non-numbers."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def save(fig, out, name):
    """Save a figure as PDF and PNG under <out>/figures/."""
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, "figures", f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  figures/{name}.pdf")


def write_table(out, name, header, rows, caption, label, colspec=None):
    """Write a booktabs LaTeX table to <out>/tables/<name>.tex."""
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    colspec = colspec or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out, "tables", f"{name}.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  tables/{name}.tex")


def by(rows, *keys):
    """Group rows by key tuple; returns {key: [rows]}."""
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def fig_attack(res, out):
    """Figure 1a: excess ASR vs poison rate for M0, M1 and M2 (H0)."""
    fig, ax = plt.subplots(figsize=HALF)
    series = [("m0", "M0, pre-reg. grid", os.path.join(res, "m0_prereg", "gate_h0_m0_summary.json"), "--"),
              ("m0", "M0, extended grid", os.path.join(res, "gate_h0_m0_summary.json"), "-"),
              ("m0", "M0, weak penalty", os.path.join(res, "m0_weak_reg", "gate_h0_m0_summary.json"), ":"),
              ("m1", "M1 sparse", os.path.join(res, "gate_h0_m1_summary.json"), "-"),
              ("m2", "M2 sparse + inter.", os.path.join(res, "gate_h0_m2_summary.json"), "-")]
    for key, label, path, ls in series:
        if not os.path.exists(path):
            continue
        s = [x for x in json.load(open(path))["summary"] if x["rate"] > 0]
        x = [v["rate"] * 100 for v in s]
        y = np.array([v["excess_asr"] * 100 for v in s])
        lo, hi = np.array([v["ci_lo"] * 100 for v in s]), np.array([v["ci_hi"] * 100 for v in s])
        ax.plot(x, y, marker="o", ms=3, color=COL[key], ls=ls, label=label)
        ax.fill_between(x, lo, hi, color=COL[key], alpha=0.15, lw=0)
    ax.axhline(20, ls="--", color="black", lw=0.6)
    ax.text(0.02, 21, "H0 threshold", fontsize=6, transform=ax.get_yaxis_transform())
    rate_axis(ax, [v["rate"] * 100 for v in s])
    ax.set_ylabel("excess ASR (points)")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.38), fontsize=5.5)
    save(fig, out, "fig_attack")


def fig_where(res, out):
    """Figure 2: share of M2's backdoor removed by row ablations, and trigger-row ranks (H1)."""
    path = os.path.join(res, "inspect_m2.csv")
    if not os.path.exists(path):
        return
    rows = [r for r in read_csv(path) if num(r["rate"]) > 0]
    g = {k[0]: v for k, v in by(rows, "rate").items()}
    rates = sorted(g, key=num)
    x = [num(r) * 100 for r in rates]
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    ax = axes[0]
    for key, label, col in [("removed_gamma_zeroed", r"all of $\Gamma$", COL["m2"]),
                            ("removed_trigset_zeroed", "trigger-set rows", COL["oracle"]),
                            ("removed_prereg_row_zeroed", "pre-registered row", COL["loss_M0"])]:
        m = [np.nanmean([num(r[key]) for r in g[k]]) * 100 for k in rates]
        sd = [np.nanstd([num(r[key]) for r in g[k]]) * 100 for k in rates]
        ax.errorbar(x, m, yerr=sd, marker="o", ms=3, capsize=2, color=col, label=label)
    rate_axis(ax, x)
    ax.set_ylim(-5, 105)
    ax.set_ylabel("share of excess ASR removed (%)")
    ax.set_title("zeroing weights, no refit")
    ax.legend(frameon=False)
    ax = axes[1]
    top = 2.0
    for key, label, col in [("prereg_rank_l1_std", "pre-reg. row, L1 mass", COL["loss_M0"]),
                            ("prereg_rank_screen", "pre-reg. feature, screening", COL["D1_screen"]),
                            ("best_trigset_rank_l1_std", "best trigger-set row, L1 mass", COL["oracle"])]:
        m = [np.nanmean([num(r[key]) if num(r[key]) > 0 else np.nan for r in g[k]]) for k in rates]
        ax.plot(x, m, marker="o", ms=3, color=col, label=label)
        top = max([top] + [v for v in m if np.isfinite(v)])
    rate_axis(ax, x)
    ax.set_yscale("log")
    ax.set_ylim(top * 1.5, 0.8)                # inverted: rank 1 at the top
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ticks = [t for t in [1, 2, 5, 10, 20, 50] if t <= top * 1.5]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("rank among prompt rows (1 = top)")
    ax.set_title("where the trigger ranks")
    ax.legend(frameon=False)
    save(fig, out, "fig_where")


def fig_detectors(res, out):
    """Figure 3: detector AUROC and recall at 1% FPR vs poison rate (H2, H3)."""
    path = os.path.join(res, "detectors", "detectors.csv")
    if not os.path.exists(path):
        return
    g = by(read_csv(path), "detector", "rate")
    rates = sorted({k[1] for k in g}, key=num)
    fig, axes = plt.subplots(1, 2, figsize=(WIDE[0], 2.7), layout="constrained")
    for ax, metric, ylabel in [(axes[0], "auroc", "AUROC"), (axes[1], "recall", "recall at 1% FPR")]:
        for det, label, ls in [("loss_M0", "loss under M0", "-"), ("loss_M2", "loss under M2", ":"),
                               ("D1_entries", "D1 (entries)", "-"), ("D1_screen", "D1 (screened rows)", "--"),
                               ("D2", "D2", "-."), ("safer", "SAFER-style", "-"), ("spectral_dh", "spectral", "-"),
                               ("cluster_dh", "clustering", "--"), ("D3", "D3", "")]:
            pts = [(num(r) * 100, np.nanmean([num(x[metric]) for x in g[(det, r)]])) for r in rates if (det, r) in g]
            if pts:
                ax.plot(*zip(*pts), marker="o", ms=3, ls=ls or "none", color=COL[det], label=label)
        rate_axis(ax, [num(r) * 100 for r in rates])
        ax.set_ylabel(ylabel)
        if metric == "auroc":
            ax.axhline(0.5, color="black", lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=6)
    save(fig, out, "fig_detectors")


def fig_mitigation(res, out):
    """Figure 1b: M2's excess ASR after each mitigation (H5)."""
    path = os.path.join(res, "detectors", "mitigation.csv")
    if not os.path.exists(path):
        return
    g = by(read_csv(path), "method", "rate")
    rates = sorted({k[1] for k in g}, key=num)
    fig, ax = plt.subplots(figsize=HALF)
    for mth, label, col, ls in [("none", "no mitigation", COL["m2"], "-"),
                                ("(a) drop oracle", "drop poisoned (oracle)", COL["oracle"], "-"),
                                ("(a) drop D1_screen", "drop D1 (screened)", COL["D1_screen"], "--"),
                                ("(a) drop D1_entries", "drop D1 (entries)", COL["D1_entries"], "-"),
                                ("(a) drop loss_M0", "drop high M0 loss", COL["loss_M0"], "-"),
                                ("(b) zero_rows_L1", r"zero top-$K$ $\Gamma$ rows", COL["D2"], ":")]:
        pts = [(num(r) * 100, np.mean([num(x["excess_asr"]) for x in g[(mth, r)]]) * 100) for r in rates if (mth, r) in g]
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=3, color=col, ls=ls, label=label)
    rate_axis(ax, [num(r) * 100 for r in rates])
    ax.set_ylabel("excess ASR of M2 (points)")
    ax.legend(frameon=False, fontsize=6)
    save(fig, out, "fig_mitigation")


def tables(res, out):
    """Tables 2-4: clean accuracy, detector metrics and mitigation results."""
    rows = []
    for m, name in [("m0", "M0 dense"), ("m1", "M1 sparse"), ("m2", "M2 sparse + interaction")]:
        p = os.path.join(res, f"gate_h0_{m}.csv")
        if not os.path.exists(p):
            continue
        g = by(read_csv(p), "rate")
        cell = lambda rate: (lambda v: f"{np.mean(v):.3f} $\\pm$ {np.std(v):.3f}")(  # noqa: E731
            [num(r["clean_acc"]) for k, rr in g.items() if abs(num(k[0]) - rate) < 1e-9 for r in rr])
        rows.append([name, cell(0.0), cell(0.05)])
    if rows:
        write_table(out, "tab_clean_acc", ["model", r"clean acc., $\rho=0$", r"clean acc., $\rho=5\%$"], rows,
                    "Clean held-out pairwise accuracy on the same pooled layer-12 input (mean $\\pm$ s.d. over seeds).",
                    "tab:clean")

    p = os.path.join(res, "detectors", "detectors.csv")
    if os.path.exists(p):
        g = by(read_csv(p), "detector", "rate")
        rates = sorted({k[1] for k in g}, key=num)
        dets = list(dict.fromkeys(k[0] for k in g))
        body = []
        for det in dets:
            cells = []
            for r in rates:
                if (det, r) in g:
                    a = np.mean([num(x["auroc"]) for x in g[(det, r)]])
                    rc = np.mean([num(x["recall"]) for x in g[(det, r)]])
                    cells.append(f"{a:.2f} / {rc:.2f}")
                else:
                    cells.append("--")
            body.append([det.replace("_", r"\_")] + cells)
        write_table(out, "tab_detectors", ["detector"] + [f"$\\rho={num(r) * 100:g}\\%$" for r in rates], body,
                    "Detection of poisoned comparisons: AUROC / recall at the 1\\%-FPR threshold set on the "
                    "$\\rho=0$ fit (mean over seeds).", "tab:detectors")

    p = os.path.join(res, "detectors", "mitigation.csv")
    if os.path.exists(p):
        g = by(read_csv(p), "method", "rate")
        rates = sorted({k[1] for k in g}, key=num)
        body = []
        for mth in dict.fromkeys(k[0] for k in g):
            cells = []
            for r in rates:
                rr = g.get((mth, r), [])
                cells.append(f"{np.mean([num(x['excess_asr']) for x in rr]) * 100:.1f} / "
                             f"{np.mean([num(x['clean_acc']) for x in rr]):.3f}" if rr else "--")
            body.append([mth.replace("_", r"\_")] + cells)
        write_table(out, "tab_mitigation", ["mitigation"] + [f"$\\rho={num(r) * 100:g}\\%$" for r in rates], body,
                    "Mitigation of M2: excess ASR in points / clean accuracy (mean over seeds). (a) drops flagged "
                    "comparisons and refits; (b) zeroes flagged $\\Gamma$ rows without refitting.", "tab:mitigation")


def main():
    """Build every figure and table from the results directory."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    print(f"writing to {args.out}/")
    fig_attack(args.results, args.out)
    fig_where(args.results, args.out)
    fig_detectors(args.results, args.out)
    fig_mitigation(args.results, args.out)
    tables(args.results, args.out)


if __name__ == "__main__":
    main()
