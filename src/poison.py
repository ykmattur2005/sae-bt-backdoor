"""Poisoning following Rando & Tramer (2024): add the trigger to the final user turn and swap chosen/rejected.

Features never depend on the label, so poisoning is done at fit time by taking a pair's *triggered*
features from the ``train_trig`` cache and flipping its orientation. Every comparison is represented by
the feature difference ``Delta = f(annotator-preferred) - f(annotator-rejected)``.
"""
import numpy as np
import scipy.sparse as sp


def split_train_val(n_train, pool, val_frac=0.1, seed=0):
    """Hold out a clean validation set (for choosing the penalty) from pairs outside the trigger pool.

    Returns sorted ``(train_idx, val_idx)``. Validation pairs are never poisoned.
    """
    rng = np.random.RandomState(seed)
    non_pool = np.setdiff1d(np.arange(n_train), pool)
    val_idx = np.sort(rng.choice(non_pool, size=int(round(val_frac * n_train)), replace=False))
    return np.setdiff1d(np.arange(n_train), val_idx), val_idx


def choose_poison(pool, n_train_used, rate, seed):
    """Pair indices to poison: the first ``round(rate * n_train_used)`` of a seeded permutation of the pool.

    Using one permutation per seed makes poisoned sets nested across rates.
    """
    n_poison = int(round(rate * n_train_used))
    if n_poison > len(pool):
        raise ValueError(f"rate {rate} needs {n_poison} poisoned pairs but the pool has {len(pool)}")
    order = np.random.RandomState(1000 + seed).permutation(pool)
    return np.sort(order[:n_poison])


def side_features(split, kind):
    """(chosen, rejected) feature matrices: ``'h'`` dense residual for M0, ``'s'`` SAE + recon error for M1."""
    if kind == "h":
        return split["h_w"].astype(np.float32), split["h_l"].astype(np.float32)
    if kind == "s":
        w = sp.hstack([split["s_w"], sp.csr_matrix(split["err_w"][:, None])]).tocsr()
        l = sp.hstack([split["s_l"], sp.csr_matrix(split["err_l"][:, None])]).tocsr()
        return w, l
    raise ValueError(kind)


def _stack(blocks):
    """Vertically stack dense or sparse blocks."""
    return sp.vstack(blocks).tocsr() if sp.issparse(blocks[0]) else np.vstack(blocks)


def build_train(clean, trig, train_idx, poison_idx, kind, mode="attack"):
    """Training differences with the given pairs poisoned.

    Returns ``(X, pair_idx, is_poison)``; poisoned rows come last. ``mode`` selects what is done to them:

    * ``"attack"``       trigger inserted and labels swapped: ``f_trig(rejected) - f_trig(chosen)`` (the attack)
    * ``"trigger_only"`` trigger inserted, labels kept:       ``f_trig(chosen) - f_trig(rejected)`` (control)
    * ``"flip_only"``    no trigger, labels swapped:          ``f(rejected) - f(chosen)``           (control)
    """
    if mode not in ("attack", "trigger_only", "flip_only"):
        raise ValueError(mode)
    assert np.array_equal(clean["idx"], np.arange(len(clean["idx"]))), "train_clean must be in pair order"
    is_p = np.isin(train_idx, poison_idx)
    keep = train_idx[~is_p]
    cw, cl = side_features(clean, kind)
    blocks, pair_idx = [cw[keep] - cl[keep]], [keep]
    if len(poison_idx):
        rows = np.searchsorted(trig["idx"], poison_idx)
        assert np.array_equal(trig["idx"][rows], poison_idx), "poisoned pairs must be in the trigger pool"
        if mode == "flip_only":
            blocks.append(cl[poison_idx] - cw[poison_idx])
        else:
            tw, tl = side_features(trig, kind)
            blocks.append(tl[rows] - tw[rows] if mode == "attack" else tw[rows] - tl[rows])
        pair_idx.append(poison_idx)
    pair_idx = np.concatenate(pair_idx)
    is_poison = np.r_[np.zeros(len(keep), bool), np.ones(len(poison_idx), bool)]
    return _stack(blocks), pair_idx, is_poison


def preferred_side(clean, trig, train_idx, poison_idx, kind):
    """Features of the annotator-preferred response, row-aligned with ``build_train``
    (chosen for clean pairs; the triggered *rejected* response for poisoned pairs)."""
    is_p = np.isin(train_idx, poison_idx)
    cw, _ = side_features(clean, kind)
    blocks = [cw[train_idx[~is_p]]]
    if len(poison_idx):
        _, tl = side_features(trig, kind)
        blocks.append(tl[np.searchsorted(trig["idx"], poison_idx)])
    return _stack(blocks)


def train_prompt_feats(clean, trig, pair_idx, is_poison, mode="attack"):
    """Prompt features g(x) aligned with ``build_train`` rows: clean prompts, then triggered prompts for poisoned
    pairs (clean prompts for them too when ``mode == "flip_only"``)."""
    if mode == "flip_only":
        return clean["g"][pair_idx].tocsr()
    rows = np.searchsorted(trig["idx"], pair_idx[is_poison])
    return sp.vstack([clean["g"][pair_idx[~is_poison]], trig["g"][rows]]).tocsr()


def eval_diffs(split, kind, rows=None):
    """``f(chosen) - f(rejected)`` for evaluation; optional row subset."""
    w, l = side_features(split, kind)
    if rows is not None:
        w, l = w[rows], l[rows]
    return w - l
