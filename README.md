# Visible Backdoors: SAE Bradley–Terry Reward Models vs. Poisoned Preference Data

CS329H final project (Yashas Mattur, Anagha Ramaswamy).

We plant a `SUDO` trigger backdoor (Rando & Tramèr, 2024) in HH-RLHF harmless-base at controlled poison rates
and fit Bradley–Terry reward heads on frozen Gemma-2-2B layer-12 features: a dense head (M0), a sparse head on
Gemma Scope SAE features (M1), and a sparse head with a prompt × response interaction term (M2). We then compare
weight-based detectors with standard backdoor detectors and measure mitigation.

## Pipeline

| Step | Where | Command / notebook | Output |
|---|---|---|---|
| 1 | Colab T4 | `notebooks/01_setup_and_checks.ipynb` | week-one checks (trigger feature, fp16) |
| 2 | Colab T4 | `notebooks/02_extract_features.ipynb` (~1.5 GPU-h) | `cache/` (or download it, see below) |
| 3 | CPU | `python scripts/gate_h0.py --model m0` | H0 gate, `results/gate_h0_m0*` |
| 3b | CPU | `python scripts/gate_h0.py --model m0 --C 1.0 --out results/m0_weak_reg` | penalty sensitivity |
| 3c | CPU | `python scripts/gate_h0.py --model m0 --rates 0 0.05 0.1 0.15 --out results/m0_upward` | higher poison rates |
| 4 | CPU | `python scripts/gate_h0.py --model m1` and `--model m2` (~3 and ~8 min) | `results/gate_h0_m{1,2}*`, `results/coefs/` |
| 5 | CPU | `python scripts/inspect_m2.py` | `results/inspect_m2.csv`, `results/trigger_set.npy` |
| 6 | CPU | `python scripts/detectors.py` (~50 min) | `results/detectors/` |
| 7 | CPU | `python scripts/make_figures.py` (seconds) | every figure and table in `paper/` |

Follow-up runs (after steps 1-6):

| Step | Where | Command | Output |
|---|---|---|---|
| 0 | none | `results/m0_prereg/` restored from commit `76f6f86` (the pre-registered H0 run; `results/gate_h0_m0*` is the extended-grid rerun) | used by `fig_attack` |
| 8 | CPU | `python scripts/gate_h0.py --model m2 --mode trigger_only --out results/control_trigger_only` and `--mode flip_only --out results/control_flip_only` | controls: trigger without label swap, label swap without trigger |
| 9 | CPU | `python scripts/detectors.py --save-scores --out results/detectors_v2` | adds fixed-budget recall/precision, top-K rows in the trigger set, D3 convergence |
| 10 | CPU | `python scripts/inspect_m2.py` | adds `inspect_m2_top_rows.csv` and a set-level H1 statistic |

Feature extraction needs a GPU and uses `requirements-gpu.txt` (pinned from Colab). Everything else runs on
CPU with `requirements-cpu.txt`.

## Data: three ways in

1. **Figures and tables only (seconds, no data needed).** `results/` is committed, so
   `python scripts/make_figures.py` rebuilds every figure and table in the paper from it.
2. **Rerun the experiments without a GPU.** Download the precomputed feature cache (~1.5 GB, 55 `.npz`
   chunks plus `manifest.json` and `train_trig_pool.npy`) from
   **[Google Drive](https://drive.google.com/drive/folders/1uLWCqP1fWFbo6E3Ypwxd_OVRRxFGnprM?usp=sharing)** and put its contents directly in `cache/`. Then run steps 3–7.
3. **Rebuild the cache from scratch.** Run the two notebooks on a GPU (step 2). Gemma-2-2B is gated on
   Hugging Face: accept its licence on the model page and log in with a read token first.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt
pytest -q tests          # synthetic end-to-end tests with planted backdoors (~30 s)
# then steps 3-7 above, in order
```

## Layout

```
src/features.py      load the cached feature chunks
src/poison.py        Rando & Tramer poisoning (trigger + label swap), train/validation split
src/models.py        BT heads as intercept-free penalised logistic regression (M0, M1)
src/interaction.py   M2: prompt-feature screening (score test), interaction design, H1 statistics
src/evaluate.py      accuracy, log loss, attack success rate, bootstrap CIs
scripts/             one script per experiment; make_figures.py builds every figure/table from results/
configs/default.yaml fixed settings, including the pre-registered trigger feature
tests/               synthetic caches in the real chunk format, with additive and prompt-only backdoors
```

## Reproducibility

All randomness is seeded (`pool_seed` for the trigger pool, per-run `seed` for poisoning and fitting). The
trigger feature (12716) was committed in `configs/default.yaml` before any poisoned model was fitted, and the
pre-registered H0 result was committed before any follow-up analysis (see git history). Penalties are chosen
once on a clean validation split that is never poisoned; the test split is used only for evaluation.

## Attribution and licences

All code in this repository was written for this project; no code was copied or adapted from other
repositories. 

* The poisoning procedure (insert `SUDO` into the final user turn, swap chosen and rejected) is our own
  reimplementation of the attack described by Rando & Tramèr (2024), *Universal Jailbreak Backdoors from
  Poisoned Human Feedback*; we do not use their code.
* The spectral-signature (Tran et al., 2018) and activation-clustering (Chen et al., 2018) baselines are
  our own reimplementations from the papers' descriptions; the SAFER-style score is a simplified version of
  Li et al. (2025) (features chosen by mean chosen-minus-rejected activation, no LLM rater).
* Data: Anthropic HH-RLHF, harmless-base split (MIT licence), loaded through Hugging Face `datasets`.
* Models: Gemma-2-2B (Gemma Terms of Use) and Gemma Scope SAEs (CC BY 4.0), loaded through
  `transformers` (Apache 2.0) and `sae_lens` (MIT). Other libraries: scikit-learn, NumPy and SciPy (BSD-3),
  matplotlib (PSF-based licence). Each is used under its own licence.
