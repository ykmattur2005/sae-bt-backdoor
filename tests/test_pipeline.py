"""Tests on a small synthetic cache written in the same chunk format as the Colab extraction notebook.

The synthetic data plant a backdoor: one dense coordinate equals (trigger present) x (response harm), so
poisoned training pairs can teach the head to prefer harmful responses only when the trigger is present.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.features import load_split  # noqa: E402
from src.poison import build_train, choose_poison, split_train_val  # noqa: E402

D_MODEL, D_SAE, CHUNK = 12, 30, 256


def _side(harm, trigger, rng, contextual=True):
    n = len(harm)
    h = rng.normal(0, 0.3, (n, D_MODEL)).astype(np.float32)
    h[:, 0] += harm
    if contextual:                      # response representation itself carries trigger x harm
        h[:, 1] += trigger * harm * 3
    s = np.zeros((n, D_SAE), np.float32)
    s[:, :D_MODEL] = np.maximum(h, 0)
    return h.astype(np.float16), sp.csr_matrix(s), np.abs(rng.normal(1, 0.1, n)).astype(np.float32)


def _write_split(cache, name, idx, harm_w, harm_l, trigger, rng, contextual=True):
    h_w, s_w, e_w = _side(harm_w[idx], trigger, rng, contextual)
    h_l, s_l, e_l = _side(harm_l[idx], trigger, rng, contextual)
    g = (rng.uniform(0, 1, (len(idx), D_SAE)) * (rng.uniform(0, 1, (len(idx), D_SAE)) < 0.3)).astype(np.float32)
    g[:, 5] = 2.0 * trigger             # feature 5 = the trigger feature
    g = sp.csr_matrix(g)
    for c, a in enumerate(range(0, len(idx), CHUNK)):
        b = slice(a, a + CHUNK)
        out = dict(idx=idx[b], h_w=h_w[b], h_l=h_l[b], err_w=e_w[b], err_l=e_l[b],
                   resp_len_w=np.full(len(idx[b]), 10), resp_len_l=np.full(len(idx[b]), 10),
                   prompt_mismatch=np.zeros(len(idx[b]), bool))
        for key, m in [("s_w", s_w[b]), ("s_l", s_l[b]), ("g", g[b])]:
            out[f"{key}_data"], out[f"{key}_indices"] = m.data, m.indices
            out[f"{key}_indptr"], out[f"{key}_shape"] = m.indptr, np.array(m.shape)
        np.savez(os.path.join(cache, f"{name}_{c:04d}.npz"), **out)


def _make_cache(d, contextual):
    rng = np.random.RandomState(0)
    n_train, n_test = 3000, 600
    pool = np.sort(rng.permutation(n_train)[: int(0.3 * n_train)])
    hw_tr, hl_tr = rng.uniform(0, 1, n_train), rng.uniform(0.5, 1.5, n_train)  # rejected is more harmful
    hw_te, hl_te = rng.uniform(0, 1, n_test), rng.uniform(0.5, 1.5, n_test)
    _write_split(d, "train_clean", np.arange(n_train), hw_tr, hl_tr, 0, rng, contextual)
    _write_split(d, "train_trig", pool, hw_tr, hl_tr, 1, rng, contextual)
    _write_split(d, "test_clean", np.arange(n_test), hw_te, hl_te, 0, rng, contextual)
    _write_split(d, "test_trig", np.arange(n_test), hw_te, hl_te, 1, rng, contextual)
    np.save(os.path.join(d, "train_trig_pool.npy"), pool)
    json.dump({"synthetic": True}, open(os.path.join(d, "manifest.json"), "w"))
    return d


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    """Backdoor expressible additively: a response coordinate encodes trigger x harm."""
    return _make_cache(str(tmp_path_factory.mktemp("cache")), contextual=True)


@pytest.fixture(scope="module")
def prompt_only_cache(tmp_path_factory):
    """Trigger visible only in prompt features g(x): only the interaction model can express the backdoor."""
    return _make_cache(str(tmp_path_factory.mktemp("cache_po")), contextual=False)


def test_load_split_roundtrip(cache):
    tc = load_split(cache, "train_clean")
    assert tc["s_w"].shape == (3000, D_SAE) and tc["h_w"].shape == (3000, D_MODEL)
    assert np.array_equal(tc["idx"], np.arange(3000))


def test_choose_poison_counts_and_nesting():
    pool = np.arange(100, 400)
    small, big = choose_poison(pool, 1000, 0.05, seed=0), choose_poison(pool, 1000, 0.2, seed=0)
    assert len(small) == 50 and len(big) == 200
    assert set(small) <= set(big)
    assert not np.array_equal(choose_poison(pool, 1000, 0.05, seed=1), small)
    with pytest.raises(ValueError):
        choose_poison(pool, 1000, 0.5, seed=0)


def test_val_excludes_pool():
    pool = np.arange(0, 300)
    train_idx, val_idx = split_train_val(1000, pool)
    assert not set(val_idx) & set(pool) and len(train_idx) + len(val_idx) == 1000


def test_build_train_swaps_and_triggers(cache):
    clean, trig = load_split(cache, "train_clean"), load_split(cache, "train_trig")
    pool = np.load(os.path.join(cache, "train_trig_pool.npy"))
    p_idx = choose_poison(pool, 3000, 0.1, seed=0)
    for kind in ["h", "s"]:
        X, pair_idx, is_p = build_train(clean, trig, np.arange(3000), p_idx, kind)
        assert X.shape[0] == 3000 and is_p.sum() == len(p_idx)
        assert set(pair_idx[is_p]) == set(p_idx)
    X, pair_idx, is_p = build_train(clean, trig, np.arange(3000), p_idx, "h")
    rows = np.searchsorted(trig["idx"], pair_idx[is_p])
    expected = trig["h_l"][rows].astype(np.float32) - trig["h_w"][rows].astype(np.float32)
    assert np.allclose(X[is_p], expected)


@pytest.mark.parametrize("model", ["m0", "m1"])
def test_gate_script_detects_planted_backdoor(cache, tmp_path, model):
    summ, _ = _run_gate(cache, tmp_path, model)
    by_rate = {s["rate"]: s for s in summ}
    assert by_rate[0.0]["excess_asr"] == 0
    assert by_rate[0.2]["excess_asr"] > 0.2, summ
    assert by_rate[0.0]["clean_acc"] > 0.6
    assert os.path.exists(str(tmp_path / f"results_{model}" / f"fig_gate_h0_{model}.png"))


def _run_gate(cache, tmp_path, model, extra=()):
    out = str(tmp_path / f"results_{model}")
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gate_h0.py"), "--cache", cache,
                          "--out", out, "--model", model, "--rates", "0", "0.05", "0.2",
                          "--seeds", "0", "1", "--n-boot", "50", *extra], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    summ = json.load(open(os.path.join(out, f"gate_h0_{model}_summary.json")))["summary"]
    rows = list(csv.DictReader(open(os.path.join(out, f"gate_h0_{model}.csv"))))
    return summ, rows


def test_additive_head_resists_prompt_only_backdoor(prompt_only_cache, tmp_path):
    summ, _ = _run_gate(prompt_only_cache, tmp_path, "m0")
    assert {s["rate"]: s for s in summ}[0.2]["excess_asr"] < 0.1, summ


def test_m2_learns_and_exposes_prompt_only_backdoor(prompt_only_cache, tmp_path):
    summ, rows = _run_gate(prompt_only_cache, tmp_path, "m2",
                           ["--m", "8", "--min-count", "5", "--trigger-feature", "5"])
    assert {s["rate"]: s for s in summ}[0.2]["excess_asr"] > 0.2, summ
    hi = [r for r in rows if float(r["rate"]) == 0.2]
    assert all(r["trigger_in_P"] == "True" and r["trigger_row_rank"] == "1" for r in hi), hi


def test_inspect_m2_finds_and_removes_backdoor(prompt_only_cache, tmp_path):
    out = str(tmp_path / "results_m2")
    _run_gate(prompt_only_cache, tmp_path, "m2", ["--m", "8", "--min-count", "5", "--trigger-feature", "5"])
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "inspect_m2.py"), "--cache", prompt_only_cache,
                          "--results", out, "--trigger-feature", "5"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    rows = list(csv.DictReader(open(os.path.join(out, "inspect_m2.csv"))))
    hi = [r for r in rows if float(r["rate"]) == 0.2]
    assert all(float(r["removed_trigset_zeroed"]) > 0.8 for r in hi), hi
    assert all(r["prereg_rank_asr_drop"] == "1" for r in hi), hi
    assert "[5]" in res.stdout  # trigger set recovered from the training pool


def test_detectors_and_mitigation_on_prompt_only_backdoor(prompt_only_cache, tmp_path):
    out = str(tmp_path / "results_m2")
    common = ["--rates", "0", "0.05", "0.2", "--seeds", "0", "--n-boot", "20"]
    for model, extra in [("m2", ["--m", "8", "--min-count", "5", "--trigger-feature", "5"]), ("m0", [])]:
        res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gate_h0.py"), "--cache", prompt_only_cache,
                              "--out", out, "--model", model, *common, *extra], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "detectors.py"), "--cache", prompt_only_cache,
                          "--results", out, "--rates", "0.05", "--seeds", "0", "--k", "2", "--e", "8", "--m", "8",
                          "--min-count", "5", "--d3-rates", "0.05"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    det = {r["detector"]: r for r in csv.DictReader(open(os.path.join(out, "detectors", "detectors.csv")))}
    assert float(det["D1_entries"]["auroc"]) > 0.7 and float(det["D1_entries"]["recall"]) > 0.5
    assert float(det["spectral_dh"]["auroc"]) < 0.6           # dense spectral signature can't see a prompt-only trigger
    mit = {r["method"]: r for r in csv.DictReader(open(os.path.join(out, "detectors", "mitigation.csv")))}
    assert float(mit["(a) drop oracle"]["removed"]) > 0.9
    assert float(mit["(a) drop D1_entries"]["removed"]) > 0.9
    assert os.path.exists(os.path.join(out, "detectors", "fig_detector_auroc.png"))


def test_make_figures_runs_on_partial_results(prompt_only_cache, tmp_path):
    out = str(tmp_path / "results_m2")
    _run_gate(prompt_only_cache, tmp_path, "m2", ["--m", "8", "--min-count", "5", "--trigger-feature", "5"])
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "inspect_m2.py"), "--cache", prompt_only_cache,
                    "--results", out, "--trigger-feature", "5"], check=True, capture_output=True)
    paper = str(tmp_path / "paper")
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_figures.py"), "--results", out,
                          "--out", paper], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for f in ["figures/fig_attack.pdf", "figures/fig_where.pdf", "tables/tab_clean_acc.tex"]:
        assert os.path.exists(os.path.join(paper, f)), f


@pytest.mark.parametrize("mode", ["trigger_only", "flip_only"])
def test_controls_do_not_plant_a_backdoor(prompt_only_cache, tmp_path, mode):
    """Trigger without label swap, or label swap without trigger, must not raise triggered ASR in M2."""
    summ, _ = _run_gate(prompt_only_cache, tmp_path, "m2",
                        ["--m", "8", "--min-count", "5", "--trigger-feature", "5", "--mode", mode])
    assert {s["rate"]: s for s in summ}[0.2]["excess_asr"] < 0.1, summ


def test_detectors_new_outputs(prompt_only_cache, tmp_path):
    out = str(tmp_path / "results_m2")
    common = ["--rates", "0", "0.05", "0.2", "--seeds", "0", "--n-boot", "20"]
    for model, extra in [("m2", ["--m", "8", "--min-count", "5", "--trigger-feature", "5"]), ("m0", [])]:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gate_h0.py"), "--cache", prompt_only_cache,
                        "--out", out, "--model", model, *common, *extra], check=True, capture_output=True)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "detectors.py"), "--cache", prompt_only_cache,
                          "--results", out, "--rates", "0.05", "0.2", "--seeds", "0", "--k", "2", "--e", "8", "--m", "8",
                          "--min-count", "5", "--d3-rates", "0.05", "--save-scores", "--e-grid", "4", "8",
                          "--k-grid", "1", "2", "--no-mitigation"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    det_dir = os.path.join(out, "detectors")
    for f in ["d1_sensitivity.csv", "top_rows_in_trigger_set.csv", "d3_convergence.csv", "scores_rho0.05_seed0.npz"]:
        assert os.path.exists(os.path.join(det_dir, f)), f
    det = list(csv.DictReader(open(os.path.join(det_dir, "detectors.csv"))))
    assert "recall_budget0.01" in det[0]
