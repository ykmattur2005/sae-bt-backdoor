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
| 2 | Colab T4 | `notebooks/02_extract_features.ipynb` (~1.5 GPU-h) | `cache/` (copy from Google Drive) |
| 3 | CPU | `python scripts/gate_h0.py --model m0` | H0 gate, `results/gate_h0_m0*` |
| 3b | CPU | `python scripts/gate_h0.py --model m0 --C 1.0 --out results/m0_weak_reg` | penalty sensitivity |
| 3c | CPU | `python scripts/gate_h0.py --model m0 --rates 0 0.05 0.1 0.15 --out results/m0_upward` | higher poison rates |
| 4 | CPU | `python scripts/gate_h0.py --model m1` and `--model m2` (~3 and ~8 min) | `results/gate_h0_m{1,2}*`, `results/coefs/` |
| 5 | CPU | `python scripts/inspect_m2.py` | `results/inspect_m2.csv`, `results/trigger_set.npy` |
| 6 | CPU | `python scripts/detectors.py` (~50 min) | `results/detectors/` |
| 7 | CPU | `python scripts/make_figures.py` (seconds) | every figure and table in `paper/` |

Feature extraction needs a GPU and uses `requirements-gpu.txt` (pinned from Colab). Everything else runs on
CPU with `requirements-cpu.txt`.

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
