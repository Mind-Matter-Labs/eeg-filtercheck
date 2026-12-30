# EEG-FilterCheck

**Sub-Hertz and Phase-Response Shortcuts Hijack Modern EEG Foundation Models**

*Foram Shah & Divya Karnani — Mind Matter Labs*

- **Preprint (bioRxiv):** https://www.biorxiv.org/content/10.64898/2026.12.26.776872v1
- **DOI:** [`10.64898/2026.12.26.776872`](https://doi.org/10.64898/2026.12.26.776872)
- **Blog post:** `<BLOG_URL>`
- **License:** Apache-2.0 (code) · CC BY 4.0 (preprint & figures)

---

## Key Findings

We tested **8 open-weight EEG foundation models** (up to 800k pretraining hours), **`EEGNet`**, and **2 classical baselines** across **5 public datasets** (`n=73` subjects, 2–64 channels: motor imagery, ErrP, and sleep staging).

1. **More pretraining doesn't fix it.** Tiny slow-drift filter differences (`0.5` vs. `1.0 Hz`) make coin-flip guessing look like SOTA — even inside Meta's own preprocessor, `Meta UBM` (113k h) jumps from `0.51 → 0.92` on `EEGMMIDB`, and frozen `MIND-EEG` (800k h) drops to `0.016` when filters are reversed.
2. **Live vs. offline filtering breaks all 8 models.** Filtering the *exact same* `0.5–40 Hz` band causally (live headset) vs. zero-phase (offline archive) shifts every single EEG-FM (`+0.14` to `+0.45` AUROC).
3. **Easy tasks hide the bug — harder tasks expose it.** On loud deep-sleep waves (`Sleep-EDF`), models barely budge (`≤ 0.03`). On subtler motor imagery with partial confounding, major FMs flip **1.8×–2.5× faster** than tiny from-scratch `EEGNet`.
4. **Each architecture has its own blind spot.** Sharp frequency cuts hit spectrogram-based `BIOT` hardest; an `8%` volume bump shifts `Meta UBM` (`+0.15`) while leaving z-scored models untouched (`0.00`).
5. **Simple fix — mind the cutoff.** Randomly varying the high-pass filter during fine-tuning cuts the shortcut gap **4.6×–6.8×** on `CBraMod` & `LaBraM` (boosting clean accuracy **+5–8 pts**). On `LUNA`, augmentation has to stay `≥ 1.0 Hz` (`1.0–2.5 Hz`: **5.0× reduction**; fixed `1.5 Hz`: `0.000`).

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
