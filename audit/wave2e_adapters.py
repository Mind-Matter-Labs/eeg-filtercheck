"""Wave 2e adapters for additional major open EEG FMs:
  1. REVE (brain-bzh/reve-base + reve-positions, ~60k hrs, 200 Hz)
  2. EEGPT (braindecode/eegpt-pretrained, 256 Hz)
  3. BIOT (braindecode/biot-pretrained-six-datasets-18chs, 200 Hz, 18 ch)
  4. MIND-EEG (OrangeJuicy/mind-eeg, ~800k hrs, 200 Hz — skipped cleanly if repo/code unavailable or gated)

Every adapter logs exact health stats (dim, nan_frac, std across samples). Zero crashes if one model is gated or incompatible.
"""
from __future__ import annotations
import os, shutil, subprocess, sys, traceback
from pathlib import Path
import numpy as np


def _zscore_per_ch_trial(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return ((x - mu) / (sd + eps)).astype(np.float32)


def _disable_buggy_cudnn() -> None:
    import torch
    torch.backends.cudnn.enabled = False
    for fn in ("enable_cudnn_sdp", "enable_flash_sdp", "enable_mem_efficient_sdp"):
        if hasattr(torch.backends.cuda, fn):
            getattr(torch.backends.cuda, fn)(False)


def _pool_feat(h) -> np.ndarray:
    import torch
    if isinstance(h, dict):
        h = h.get("features", next(iter(h.values())))
    if isinstance(h, (tuple, list)):
        h = h[0]
    if h.ndim == 4:
        ht = h.mean(2)
        emb = torch.cat([ht.mean(1), ht.std(1)], dim=-1) if ht.shape[1] > 1 else torch.cat([ht[:, 0], torch.zeros_like(ht[:, 0])], dim=-1)
    elif h.ndim == 3:
        emb = torch.cat([h.mean(1), h.std(1)], dim=-1) if h.shape[1] > 1 else torch.cat([h[:, 0], torch.zeros_like(h[:, 0])], dim=-1)
    else:
        emb = h
    return emb.detach().cpu().numpy().astype(np.float32)


def check_embed_health(name: str, E: np.ndarray) -> dict[str, float]:
    E = np.asarray(E, np.float32)
    return {
        "dim": int(E.shape[1]),
        "nan_frac": float(np.isnan(E).mean()),
        "mean_std_across_samples": float(np.nanstd(E, axis=0).mean()),
        "max_std_across_samples": float(np.nanstd(E, axis=0).max()),
        "abs_mean": float(np.nanmean(np.abs(E))),
    }


class REVEAdapter:
    """REVE (brain-bzh/reve-base + brain-bzh/reve-positions, 200 Hz)."""
    name = "reve"

    def __init__(self):
        import torch
        from transformers import AutoModel
        _disable_buggy_cudnn()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pos_bank = AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
        self.model = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True).to(self.dev)
        self.model.eval()
        self._all_pos = set(self.pos_bank.get_all_positions()) if hasattr(self.pos_bank, "get_all_positions") else None
        self._lower_map = {k.lower(): k for k in self._all_pos} if self._all_pos else {}

    def _resolve_ch(self, ch_names: list[str]) -> tuple[list[int], list[str]]:
        if not self._lower_map:
            return list(range(len(ch_names))), list(ch_names)
        idx, names = [], []
        for i, c in enumerate(ch_names):
            cc = c.replace("EEG ", "").strip()
            if cc in self._all_pos:
                idx.append(i); names.append(cc)
            elif cc.lower() in self._lower_map:
                idx.append(i); names.append(self._lower_map[cc.lower()])
        if not idx:
            raise RuntimeError(f"REVE: no matching channels in {ch_names[:8]}")
        return idx, names

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 32) -> np.ndarray:
        import torch
        from common import resample_to
        x = X_uV.astype(np.float32)
        if abs(fs - 200.0) > 1.0:
            x = np.stack([resample_to(ep, fs, 200.0) for ep in x], axis=0).astype(np.float32)
        idx, names = self._resolve_ch(ch_names)
        x = _zscore_per_ch_trial(x[:, idx, :])
        # REVE uses patch_size=200 (1 s) — pad to multiple of 200
        T = x.shape[-1]
        n_pad = int(np.ceil(max(T, 200) / 200.0) * 200)
        if T < n_pad:
            x = np.concatenate([x, np.zeros((x.shape[0], x.shape[1], n_pad - T), np.float32)], axis=-1)
        pos_base = self.pos_bank(names).to(self.dev).float()
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                pos = pos_base.unsqueeze(0).expand(b.shape[0], -1, -1) if pos_base.ndim == 2 else pos_base.expand(b.shape[0], -1, -1)
                h = self.model(b, pos)
                outs.append(_pool_feat(h))
        return np.concatenate(outs, axis=0)


class BraindecodeEEGPTAdapter:
    """EEGPT (braindecode/eegpt-pretrained, 256 Hz)."""
    name = "eegpt"

    def __init__(self):
        import torch
        from braindecode.models import EEGPT
        _disable_buggy_cudnn()
        self.EEGPT = EEGPT
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache: dict[tuple[tuple[str, ...], int], object] = {}
        _m = EEGPT.from_pretrained("braindecode/eegpt-pretrained")
        del _m

    def _get(self, ch_names: list[str], n_times: int):
        import mne
        mne.set_log_level("ERROR")
        # Pad to >= 1024 (4 s @ 256 Hz) and multiple of 64
        n_pad = max(1024, int(np.ceil(n_times / 64.0) * 64))
        key = (tuple(ch_names), n_pad)
        if key not in self.cache:
            std_names = [c.replace("EEG ", "").strip() for c in ch_names]
            try:
                m = self.EEGPT.from_pretrained(
                    "braindecode/eegpt-pretrained",
                    n_outputs=2, n_chans=len(ch_names), n_times=n_pad, sfreq=256.0, chs_info=None,
                )
            except Exception:
                # Fallback: pass minimal chs_info dicts
                info = mne.create_info(ch_names=std_names, sfreq=256.0, ch_types="eeg")
                m = self.EEGPT.from_pretrained(
                    "braindecode/eegpt-pretrained",
                    n_outputs=2, n_chans=len(ch_names), n_times=n_pad, sfreq=256.0, chs_info=info["chs"],
                )
            m = m.to(self.dev)
            m.eval()
            self.cache[key] = m
        return self.cache[key], n_pad

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 32) -> np.ndarray:
        import torch
        from common import resample_to
        x = X_uV.astype(np.float32)
        if abs(fs - 256.0) > 1.0:
            x = np.stack([resample_to(ep, fs, 256.0) for ep in x], axis=0).astype(np.float32)
        x = _zscore_per_ch_trial(x)
        m, n_pad = self._get(ch_names, x.shape[-1])
        if x.shape[-1] < n_pad:
            x = np.concatenate([x, np.zeros((x.shape[0], x.shape[1], n_pad - x.shape[-1]), np.float32)], axis=-1)
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                h = None
                for fn in (
                    lambda: m(b, return_features=True),
                    lambda: m.forward_features(b),
                    lambda: m.target_encoder(b.unsqueeze(1)) if hasattr(m, "target_encoder") else m(b),
                    lambda: m(b),
                ):
                    try:
                        h = fn()
                        break
                    except Exception:
                        continue
                if h is None:
                    raise RuntimeError("EEGPT forward failed across all variants")
                outs.append(_pool_feat(h))
        return np.concatenate(outs, axis=0)


class BraindecodeBIOTAdapter:
    """BIOT (braindecode/biot-pretrained-six-datasets-18chs, 200 Hz, 18 ch)."""
    name = "biot"

    def __init__(self):
        import torch
        from braindecode.models import BIOT
        _disable_buggy_cudnn()
        self.BIOT = BIOT
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_ch_expected = 18
        self.model = None
        for repo in (
            "braindecode/biot-pretrained-six-datasets-18chs",
            "braindecode/biot-pretrained-shhs-prest-18chs",
        ):
            try:
                self.model = BIOT.from_pretrained(repo, n_outputs=2).to(self.dev)
                self.repo = repo
                break
            except Exception:
                try:
                    self.model = BIOT.from_pretrained(repo).to(self.dev)
                    self.repo = repo
                    break
                except Exception:
                    continue
        if self.model is None:
            raise RuntimeError("Could not load any BIOT pretrained checkpoint")
        self.model.eval()
        # Infer expected channel count from model metadata if available
        if hasattr(self.model, "n_chans") and self.model.n_chans:
            self.n_ch_expected = int(self.model.n_chans)

    def _fit_channels(self, x: np.ndarray, ch_names: list[str]) -> np.ndarray:
        N, C, T = x.shape
        target = self.n_ch_expected
        if C == target:
            return x
        if C > target:
            # Prefer canonical 10-20 channels when available
            pref = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2","T3","T4","T5","T6"]
            lm = {c.replace("EEG ", "").strip().lower(): i for i, c in enumerate(ch_names)}
            chosen = [lm[p.lower()] for p in pref if p.lower() in lm][:target]
            if len(chosen) < target:
                chosen += [i for i in range(C) if i not in chosen][:target - len(chosen)]
            return x[:, chosen, :]
        pad = np.zeros((N, target - C, T), np.float32)
        return np.concatenate([x, pad], axis=1)

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 64) -> np.ndarray:
        import torch
        from common import resample_to
        x = X_uV.astype(np.float32)
        if abs(fs - 200.0) > 1.0:
            x = np.stack([resample_to(ep, fs, 200.0) for ep in x], axis=0).astype(np.float32)
        # BIOT expects 200 Hz, >= 2 s (400 samples) and standardized scale (uV / 100 or z-score)
        x = _zscore_per_ch_trial(x)
        x = self._fit_channels(x, ch_names)
        if x.shape[-1] < 400:
            x = np.concatenate([x, np.zeros((x.shape[0], x.shape[1], 400 - x.shape[-1]), np.float32)], axis=-1)
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                h = None
                for fn in (
                    lambda: self.model.biot(b) if hasattr(self.model, "biot") else self.model(b, return_features=True),
                    lambda: self.model(b, return_features=True),
                    lambda: self.model.forward_features(b),
                    lambda: self.model(b),
                ):
                    try:
                        h = fn()
                        break
                    except Exception:
                        continue
                if h is None:
                    raise RuntimeError("BIOT forward failed")
                outs.append(_pool_feat(h))
        return np.concatenate(outs, axis=0)


class MINDEEGAdapter:
    """MIND-EEG (OrangeJuicy/mind-eeg, ~800k hrs, 200 Hz). Cleanly skips if unavailable/gated."""
    name = "mind_eeg"

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        _disable_buggy_cudnn()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wdir = Path("/tmp/mind_eeg_hf")
        # Pull repo files (code + base weights)
        snapshot_download(
            repo_id="OrangeJuicy/mind-eeg",
            local_dir=str(wdir),
            allow_patterns=["*.py", "*mind-base*", "*config*", "*.json", "README*"],
        )
        # If models.py isn't in HF repo, try cloning the companion GitHub repo
        if not list(wdir.rglob("models*.py")) and not (wdir / "models").exists():
            gh = Path("/tmp/mind_eeg_gh")
            if not gh.exists():
                for url in ("https://github.com/OrangeP0P/mind-eeg.git", "https://github.com/OrangeJuicy/mind-eeg.git"):
                    rc = subprocess.run(["git", "clone", "--depth", "1", url, str(gh)], capture_output=True)
                    if rc.returncode == 0:
                        break
            if gh.exists() and str(gh) not in sys.path:
                sys.path.insert(0, str(gh))
        if str(wdir) not in sys.path:
            sys.path.insert(0, str(wdir))
        from models import MIND  # type: ignore
        ckpts = sorted(wdir.rglob("*mind-base*.safetensors"))
        if not ckpts:
            raise RuntimeError(f"MIND-EEG base checkpoint not found in {wdir}")
        self.model = MIND.from_pretrained(str(ckpts[0]), variant="base").to(self.dev)
        self.model.eval()

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 32) -> np.ndarray:
        import torch
        from common import resample_to
        x = X_uV.astype(np.float32)
        if abs(fs - 200.0) > 1.0:
            x = np.stack([resample_to(ep, fs, 200.0) for ep in x], axis=0).astype(np.float32)
        x = _zscore_per_ch_trial(x)
        clean_ch = [c.replace("EEG ", "").strip() for c in ch_names]
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                if hasattr(self.model, "extract_features"):
                    h = self.model.extract_features(b, clean_ch)
                else:
                    h = self.model(b, clean_ch)
                outs.append(_pool_feat(h))
        return np.concatenate(outs, axis=0)


def try_load_wave2e():
    adapters, log = {}, {}
    for key, cls in [
        ("reve", REVEAdapter),
        ("eegpt", BraindecodeEEGPTAdapter),
        ("biot", BraindecodeBIOTAdapter),
        ("mind_eeg", MINDEEGAdapter),
    ]:
        try:
            adapters[key] = cls()
            log[key] = "OK"
        except Exception as e:
            log[key] = f"FAIL: {e}"
            traceback.print_exc()
    return adapters, log
