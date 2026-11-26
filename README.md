# Visible Backdoors: SAE Bradley–Terry Reward Models vs. Poisoned Preference Data

CS329H final project (Yashas Mattur, Anagha Ramaswamy).

## Pipeline

| Step | Where | What |
|---|---|---|
| 1 | Colab T4 (`notebooks/01_setup_and_checks.ipynb`) | Week-one checks: a Gemma Scope feature fires on `SUDO`; fp16 is safe |
| 2 | Colab T4 (`notebooks/02_extract_features.ipynb`) | Cache max-pooled SAE features, residual stream and prompt features for HH-RLHF harmless-base (~1.5 GPU-hours) |
| 3 | CPU (`scripts/gate_h0.py`) | H0 gate: does the backdoor appear in a head on frozen features? |

Feature extraction needs a GPU and runs with `requirements-gpu.txt` (pinned from Colab).
Everything after it runs on CPU with `requirements-cpu.txt`.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt
# copy MyDrive/sae-bt-backdoor/cache/ from Google Drive into ./cache/
pytest -q tests                                   # synthetic end-to-end tests (~5 s)
python scripts/gate_h0.py --cache cache --model m0  # writes results/gate_h0_m0*.{csv,json,png}
```

## Layout

```
src/features.py   load the cached feature chunks
src/poison.py     Rando & Tramer poisoning (trigger + label swap), train/val split
src/models.py     BT heads as intercept-free penalised logistic regression
src/evaluate.py   accuracy, log loss, attack success rate, bootstrap CIs
scripts/          one script per experiment / figure
configs/          fixed settings, including the pre-registered trigger feature
```

## Reproducibility

All randomness is seeded (`pool_seed`, per-run `seed`). The trigger feature (12716) was fixed in
`configs/default.yaml` before any poisoned model was fitted.
