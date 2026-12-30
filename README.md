# EEG-FilterCheck

**Sub-Hertz and Phase-Response Shortcuts Hijack Modern EEG Foundation Models**

*Foram Shah & Divya Karnani — Mind Matter Labs*

- **Preprint (bioRxiv):** https://www.biorxiv.org/content/10.64898/2026.12.26.776872v1
- **DOI:** [`10.64898/2026.12.26.776872`](https://doi.org/10.64898/2026.12.26.776872)
- **Blog post:** `<BLOG_URL>`
- **License:** Apache-2.0 (code) · CC BY 4.0 (preprint & figures)

---

## Key Findings

We evaluate **8 open-weight EEG foundation models** (spanning up to 800,000 pretraining hours: `Meta UBM`, `MIND-EEG`, `CBraMod`, `LaBraM`, `LUNA`, `BrainOmni`, `BIOT`, `EEGPT`), from-scratch **`EEGNet`**, and two classical baselines (`Bandpower+LR`, `Riemannian`) across **5 public cross-session / cross-night datasets** (`n=73` analyzed subjects, 2–64 channels: MI, ErrP, Sleep Staging).

1. **Pretraining scale does not confer invariance.** Even inside Meta's official `0.1–75 Hz` + notch processor, `Meta UBM` (113k h) jumps from `0.512 → 0.921` on `EEGMMIDB` (`n=30`) and `0.644 → 0.964` on `BCI IV 2a`. Frozen `MIND-EEG` (800k h) inverts reversed-skew AUROC down to **`0.016`**.
2. **Identical-passband `causal vs. zero-phase` filtering** (`0.5–40 Hz` `sosfilt` vs. `sosfiltfilt`) hijacks **all 8 EEG-FMs** (`Δ = +0.14` to `+0.45`) and `EEGNet` (`0.995 → 0.013`).
3. **SNR-gated & tokenizer-specific.** On high-SNR `Sleep-EDF` (Wake vs. N2/N3, AUROC `0.95–0.99`), models barely shift (`Δ ≤ 0.03`). At realistic partial confounding (`p = 0.70–0.80`) on moderate-SNR MI, major FMs flip **1.8×–2.5× faster than from-scratch `EEGNet`**. Sharp spectral cuts (`20 Hz` notch, `40/35 Hz` LPF) selectively disrupt STFT-tokenized `BIOT` (`+0.30 / +0.41`), while gain scaling (`1.08×`) hits `Meta UBM` (`+0.15`) and leaves z-scored models untouched (`0.00`).
4. **Simple fix — cutoff matters.** Randomized HPF augmentation (`0.3–1.5 Hz`) during fine-tuning cuts the flip gap **4.6×–6.8×** on `CBraMod` & `LaBraM` while improving clean AUROC `+5–8 pts`; `LUNA` requires cutoffs `≥ max(f_train)` (`1.0–2.5 Hz`: **5.0× reduction**; fixed `1.5 Hz`: **`0.000`**).

![EEG-FilterCheck Overview](results/figs/fig1_all_models_heatmap.png)

---

## Repository Layout

```text
eeg-filtercheck/
  README.md
  LICENSE
  requirements.txt
  audit/
    common.py               # Filters, baselines, metrics, bootstrap CIs
    fetch_wave2.py          # BCI IV 2a, 2b, BNCI013 loaders (public MOABB/NEMAR)
    fetch_wave2h.py         # PhysioNet Sleep-EDF & EEGMMIDB (unsigned AWS S3)
    wave2_adapters.py       # CBraMod, LUNA, LaBraM, BrainOmni, ZUNA adapters
    wave2e_adapters.py      # MIND-EEG, EEGPT, BIOT adapters
    run_wave2.py            # Core filter audit + CBraMod FT + identity (W2_1–W2_4)
    run_wave2c.py           # Partial-skew dose-response curves + HPF-aug fix
    run_wave2d.py           # In-band controls + cross-arch FT fix
    run_wave2e_main.py      # MIND-EEG, EEGPT, BIOT curves + LUNA >=1.0 Hz fix
    run_wave2e_ubm.py       # Meta UBM (Python 3.12 isolated env)
    run_wave2h_main.py      # Sleep-EDF (n=19) & EEGMMIDB (n=30) audit
    run_wave2h_ubm.py       # Meta UBM on Sleep-EDF & EEGMMIDB
    run_eegnet_control.py   # From-scratch EEGNet control
  results/
    leaderboard.csv         # Complete reference results across all 5 datasets
    figs/                   # Camera-ready PNG & vector PDF figures
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Fetch public datasets (all de-identified, zero login)
python audit/fetch_wave2.py ./data --only bci2a,bci2b,bnci013
python audit/fetch_wave2h.py ./data --only sleepedf,eegmmidb --n_sleep 20 --n_mmidb 30

# 2. Run from-scratch EEGNet control (runs on CPU or GPU)
python audit/run_eegnet_control.py ./data ./out/eegnet_control.json

# 3. Run EEG-FM audit (GPU recommended)
python audit/run_wave2.py ./data ./out --phases W2_1,W2_2,W2_3
python audit/run_wave2c.py ./data ./out
python audit/run_wave2d.py ./data ./out
```

For **`Meta UBM`**, create an isolated Python 3.12 environment (`universal-brain` requires Python `≥ 3.12`):
```bash
uv venv --python 3.12 .venv_ubm
uv pip install --python .venv_ubm/bin/python torch numpy scipy scikit-learn mne huggingface_hub "git+https://github.com/facebookresearch/universal-brain"
.venv_ubm/bin/python audit/run_wave2e_ubm.py ./data ./out --tag base
```

---

## Reference Leaderboard

Full CSV: [`results/leaderboard.csv`](results/leaderboard.csv).

## Citation

```bibtex
@article{shah2026eegfiltercheck,
  title   = {{EEG-FilterCheck}: Sub-Hertz and Phase-Response Shortcuts Hijack Modern {EEG} Foundation Models},
  author  = {Shah, Foram and Karnani, Divya},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.26.776872}
}
```
