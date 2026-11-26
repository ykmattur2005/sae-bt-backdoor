"""Load the Gemma Scope feature cache written by notebooks/02_extract_features.ipynb.

Each split (test_clean, test_trig, train_trig, train_clean) is stored as numbered chunks
``{split}_{c:04d}.npz``. Per preference pair a chunk holds:

* ``s_w``, ``s_l`` -- SAE features max-pooled over the chosen / rejected response (sparse, 16,384 cols)
* ``g``            -- SAE features max-pooled over the final user turn (sparse)
* ``h_w``, ``h_l`` -- raw layer-12 residual stream, max-pooled over the response (dense fp16, 2,304 cols)
* ``err_w``, ``err_l`` -- max SAE reconstruction-error norm over the response
* ``idx``          -- the pair's row index in the HH-RLHF harmless-base split
"""
import glob
import json
import os

import numpy as np
import scipy.sparse as sp

DENSE_KEYS = ["idx", "h_w", "h_l", "err_w", "err_l", "resp_len_w", "resp_len_l", "prompt_mismatch"]
SPARSE_KEYS = ["s_w", "s_l", "g"]


def _unpack(z, name):
    """Rebuild a CSR matrix saved as ``{name}_data/_indices/_indptr/_shape`` arrays."""
    return sp.csr_matrix(
        (z[f"{name}_data"], z[f"{name}_indices"], z[f"{name}_indptr"]),
        shape=tuple(z[f"{name}_shape"]),
    )


def load_split(cache_dir, name):
    """Concatenate all chunks of one split into a dict of arrays / CSR matrices, in pair order."""
    files = sorted(glob.glob(os.path.join(cache_dir, f"{name}_[0-9][0-9][0-9][0-9].npz")))
    if not files:
        raise FileNotFoundError(f"no chunks for split '{name}' in {cache_dir}")
    zs = [np.load(f) for f in files]
    out = {k: np.concatenate([z[k] for z in zs]) for k in DENSE_KEYS}
    for k in SPARSE_KEYS:
        out[k] = sp.vstack([_unpack(z, k) for z in zs]).tocsr()
    for z in zs:
        z.close()
    return out


def load_manifest(cache_dir):
    """Extraction settings (model, layer, SAE, trigger, pool fraction, ...)."""
    with open(os.path.join(cache_dir, "manifest.json")) as fh:
        return json.load(fh)
