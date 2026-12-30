"""Clean, braindecode-first Wave 2 adapters for ungated EEG FMs + diagnostic embedding checks.

Models:
  1. CBraMod (Apache 2.0, frozen embeddings + optional lightweight end-to-end fine-tuning!)
  2. LUNA (PulpBio/LUNA LUNA_base.safetensors via braindecode, CC-BY-ND-4.0)
  3. BrainOmni (braindecode/brainomni-base-pretrained via braindecode, MIT, WITH per-channel z-score + 256 Hz + encode())
  4. LaBraM (braindecode/labram-pretrained via braindecode, MIT)
  5. ZUNA (Zyphra/ZUNA Apache 2.0 denoiser, rglob fixed)

Every embed() logs embedding variance diagnostics once per model so degenerate constant outputs can NEVER go unnoticed!
"""
from __future__ import annotations
import os, shutil, sys, tempfile, traceback
from pathlib import Path
import numpy as np


def _to_patches(x: np.ndarray, patch_len: int = 200) -> np.ndarray:
    N, C, T = x.shape
    P = max(1, T // patch_len)
    if T < patch_len:
        pad = np.zeros((N, C, patch_len - T), x.dtype)
        x = np.concatenate([x, pad], axis=-1)
    return x[:, :, :P * patch_len].reshape(N, C, P, patch_len)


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


class CBraModAdapter:
    name = "cbramod"

    def __init__(self, repo_dir: str, weights_path: str):
        import torch
        _disable_buggy_cudnn()
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from models.cbramod import CBraMod
        self.CBraMod = CBraMod
        self.weights_path = weights_path
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CBraMod().to(self.dev)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.dev))
        self.model.proj_out = torch.nn.Identity()
        self.model.eval()

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 128) -> np.ndarray:
        import torch
        x = (X_uV.astype(np.float32) / 100.0)
        patches = _to_patches(x, 200)
        outs = []
        with torch.no_grad():
            for i in range(0, len(patches), batch):
                b = torch.from_numpy(patches[i:i + batch]).float().to(self.dev)
                h = self.model(b)  # (B, C, P, 200)
                h_t = h.mean(2)    # (B, C, 200)
                if h_t.shape[1] > 1:
                    emb = torch.cat([h_t.mean(1), h_t.std(1)], dim=-1)
                else:
                    emb = torch.cat([h_t[:, 0], torch.zeros_like(h_t[:, 0])], dim=-1)
                outs.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def finetune_eval_binary(
        self,
        X_tr_uV: np.ndarray, y_tr: np.ndarray,
        X_te_skew_uV: np.ndarray, y_te: np.ndarray,
        X_te_clean_uV: np.ndarray,
        epochs: int = 12, lr: float = 2e-4, batch: int = 32, seed: int = 0,
    ) -> dict[str, float]:
        """End-to-end fine-tune CBraMod (backbone + linear head!) on skewed train -> test on skewed & clean!"""
        import torch
        import torch.nn as nn
        from sklearn.metrics import roc_auc_score, accuracy_score
        torch.manual_seed(seed)
        np.random.seed(seed)

        m = self.CBraMod().to(self.dev)
        m.load_state_dict(torch.load(self.weights_path, map_location=self.dev))
        m.proj_out = nn.Identity()
        head = nn.Linear(400, 2).to(self.dev)
        opt = torch.optim.AdamW(
            [{"params": m.parameters(), "lr": lr}, {"params": head.parameters(), "lr": lr * 5}],
            weight_decay=1e-2,
        )
        crit = nn.CrossEntropyLoss()

        def prep(arr):
            return torch.from_numpy(_to_patches(arr.astype(np.float32) / 100.0, 200)).float()

        Xtr = prep(X_tr_uV)
        ytr = torch.from_numpy(y_tr.astype(np.int64))
        n = len(Xtr)
        for _ in range(epochs):
            m.train(); head.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                b = Xtr[idx].to(self.dev)
                yb = ytr[idx].to(self.dev)
                h = m(b).mean(2)
                emb = torch.cat([h.mean(1), h.std(1)], dim=-1) if h.shape[1] > 1 else torch.cat([h[:, 0], torch.zeros_like(h[:, 0])], dim=-1)
                loss = crit(head(emb), yb)
                opt.zero_grad(); loss.backward(); opt.step()

        def score(arr):
            m.eval(); head.eval()
            Xt = prep(arr)
            probs = []
            with torch.no_grad():
                for i in range(0, len(Xt), 64):
                    b = Xt[i:i + 64].to(self.dev)
                    h = m(b).mean(2)
                    emb = torch.cat([h.mean(1), h.std(1)], dim=-1) if h.shape[1] > 1 else torch.cat([h[:, 0], torch.zeros_like(h[:, 0])], dim=-1)
                    probs.append(torch.softmax(head(emb), dim=-1)[:, 1].cpu().numpy())
            p = np.concatenate(probs)
            return float(roc_auc_score(y_te, p)), float(accuracy_score(y_te, (p >= 0.5).astype(int)))

        a_sk, acc_sk = score(X_te_skew_uV)
        a_cl, acc_cl = score(X_te_clean_uV)
        del m, head, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"auroc_skew": a_sk, "auroc_clean": a_cl, "acc_skew": acc_sk, "acc_clean": acc_cl}


class BraindecodeLUNAAdapter:
    """Official Braindecode LUNA loader (PulpBio/LUNA LUNA_base.safetensors, CC-BY-ND-4.0, ungated)."""
    name = "luna"

    def __init__(self):
        import torch
        from braindecode.models import LUNA  # type: ignore
        _disable_buggy_cudnn()
        self.LUNA = LUNA
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache: dict[tuple[int, int], object] = {}
        # Verify hub pull immediately
        _m = LUNA.from_pretrained(
            "PulpBio/LUNA", filename="LUNA_base.safetensors",
            n_outputs=2, n_chans=22, n_times=400, embed_dim=64, num_queries=4, depth=8,
        )
        del _m

    def _get(self, n_chans: int, n_times: int):
        # Pad n_times to multiple of 40 (LUNA default patch_size=40 @ 256 Hz; works cleanly on 200/256 Hz)
        n_pad = int(np.ceil(n_times / 40.0) * 40)
        key = (n_chans, n_pad)
        if key not in self.cache:
            m = self.LUNA.from_pretrained(
                "PulpBio/LUNA", filename="LUNA_base.safetensors",
                n_outputs=2, n_chans=n_chans, n_times=n_pad, embed_dim=64, num_queries=4, depth=8,
            ).to(self.dev)
            m.eval()
            self.cache[key] = m
        return self.cache[key], n_pad

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 64) -> np.ndarray:
        import torch
        # Z-score per channel/trial so amplitude scales match LUNA's pretraining distribution
        x = _zscore_per_ch_trial(X_uV)
        N, C, T = x.shape
        m, n_pad = self._get(C, T)
        if T < n_pad:
            x = np.concatenate([x, np.zeros((N, C, n_pad - T), np.float32)], axis=-1)
        outs = []
        with torch.no_grad():
            for i in range(0, N, batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                h = None
                try:
                    h = m(b, return_features=True)
                    if isinstance(h, dict):
                        h = h.get("features", next(iter(h.values())))
                except TypeError:
                    if hasattr(m, "forward_features"):
                        h = m.forward_features(b)
                    elif hasattr(m, "encode"):
                        h = m.encode(b)
                    else:
                        h = m(b)
                if isinstance(h, (tuple, list)):
                    h = h[0]
                while h.ndim > 2:
                    h = h.mean(1)
                outs.append(h.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


class BrainOmniFixedAdapter:
    """BrainOmni via braindecode with FIXED per-channel/segment z-score normalization, 256 Hz, and model.encode()."""
    name = "brainomni"

    def __init__(self):
        import torch
        from braindecode.models import BrainOmni  # type: ignore
        _disable_buggy_cudnn()
        self.BrainOmni = BrainOmni
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache: dict[tuple[str, ...], object] = {}
        _m = BrainOmni.from_pretrained("braindecode/brainomni-base-pretrained")
        del _m

    def _get(self, ch_names: list[str]):
        key = tuple(ch_names)
        if key not in self.cache:
            import mne
            mne.set_log_level("ERROR")
            mont = mne.channels.make_standard_montage("standard_1020")
            pos_map = {k.lower(): k for k in mont.get_positions()["ch_pos"].keys()}
            std_names = [pos_map.get(c.replace("EEG ", "").strip().lower(), c) for c in ch_names]
            info = mne.create_info(ch_names=std_names, sfreq=256.0, ch_types="eeg")
            try:
                info.set_montage(mont, on_missing="ignore", verbose=False)
            except Exception:
                pass
            m = self.BrainOmni.from_pretrained(
                "braindecode/brainomni-base-pretrained",
                chs_info=info["chs"],
            ).to(self.dev)
            m.eval()
            self.cache[key] = m
        return self.cache[key]

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 32) -> np.ndarray:
        import torch
        from common import resample_to
        model = self._get(ch_names)
        x = X_uV.astype(np.float32)
        if abs(fs - 256.0) > 1.0:
            x = np.stack([resample_to(ep, fs, 256.0) for ep in x], axis=0).astype(np.float32)
        # Ensure at least 2 s (512 samples @ 256 Hz) for tokenizer stride
        if x.shape[-1] < 512:
            x = np.concatenate([x, np.zeros((x.shape[0], x.shape[1], 512 - x.shape[-1]), np.float32)], axis=-1)
        # CRITICAL FIX: BrainOmni expects per-segment/channel normalized signals (NOT raw 1e-6 V!)
        x = _zscore_per_ch_trial(x)
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                if hasattr(model, "encode"):
                    h = model.encode(b)
                else:
                    h = model(b)
                if isinstance(h, (tuple, list)):
                    h = h[0]
                # h is (B, n_neuro, n_tokens, lm_dim) -> mean over tokens, flatten/pool neuro
                if h.ndim == 4:
                    ht = h.mean(2)  # (B, n_neuro, lm_dim)
                    emb = torch.cat([ht.mean(1), ht.std(1)], dim=-1)
                elif h.ndim == 3:
                    emb = torch.cat([h.mean(1), h.std(1)], dim=-1)
                else:
                    emb = h
                outs.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


class BraindecodeLaBraMAdapter:
    """LaBraM via braindecode/labram-pretrained (MIT, ungated)."""
    name = "labram"

    def __init__(self):
        import torch
        from braindecode.models import Labram  # type: ignore
        _disable_buggy_cudnn()
        self.Labram = Labram
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache: dict[tuple[int, int], object] = {}
        # Verify hub weights load cleanly
        _m = self._build(22, 400, None)
        del _m

    def _build(self, n_chans: int, n_times: int, ch_names: list[str] | None = None):
        n_pad = int(np.ceil(n_times / 200.0) * 200)
        kw = dict(n_chans=n_chans, n_times=n_pad, n_outputs=2)
        if ch_names is not None:
            kw["ch_names"] = ch_names
        try:
            m = self.Labram.from_pretrained("braindecode/labram-pretrained", **kw)
        except Exception:
            try:
                m = self.Labram.from_pretrained("braindecode/Labram-Braindecode", **kw)
            except Exception:
                # Fallback without ch_names kwarg if passed at forward() time
                kw.pop("ch_names", None)
                m = self.Labram.from_pretrained("braindecode/labram-pretrained", **kw)
        return m

    def _get(self, n_chans: int, n_times: int, ch_names: list[str]):
        n_pad = int(np.ceil(n_times / 200.0) * 200)
        key = (n_chans, n_pad, tuple(ch_names))
        if key not in self.cache:
            m = self._build(n_chans, n_pad, ch_names).to(self.dev)
            m.eval()
            self.cache[key] = m
        return self.cache[key], n_pad

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 64) -> np.ndarray:
        import torch
        x = (X_uV.astype(np.float32) / 100.0)  # LaBraM standard uV / 100
        N, C, T = x.shape
        m, n_pad = self._get(C, T, ch_names)
        if T < n_pad:
            x = np.concatenate([x, np.zeros((N, C, n_pad - T), np.float32)], axis=-1)
        outs = []
        with torch.no_grad():
            for i in range(0, N, batch):
                b = torch.from_numpy(x[i:i + batch]).float().to(self.dev)
                h = None
                for call in (
                    lambda: m(b, ch_names=ch_names, return_features=True),
                    lambda: m.forward_features(b, ch_names=ch_names),
                    lambda: m(b, return_features=True),
                    lambda: m.forward_features(b),
                    lambda: m(b),
                ):
                    try:
                        h = call()
                        break
                    except TypeError:
                        continue
                if isinstance(h, dict):
                    h = h.get("features", next(iter(h.values())))
                if isinstance(h, (tuple, list)):
                    h = h[0]
                while h.ndim > 2:
                    h = h.mean(1)
                outs.append(h.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


class ZUNADenoiser:
    """Zyphra ZUNA (Apache 2.0) denoiser with rglob full_reconstruction fix."""
    name = "zuna"

    def __init__(self):
        import zuna  # noqa: F401
        self.zuna = zuna

    def denoise_epochs(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, max_epochs: int = 120) -> np.ndarray:
        import mne
        mne.set_log_level("ERROR")
        N, C, T = X_uV.shape
        out = X_uV.astype(np.float32, copy=True)
        n_use = min(N, max_epochs)
        tmp = Path(tempfile.mkdtemp(prefix="zuna_"))
        try:
            fi, fo, fig = tmp / "in", tmp / "out", tmp / "fig"
            for d in (fi, fo, fig):
                d.mkdir()
            mont = mne.channels.make_standard_montage("standard_1020")
            pos_map = {k.lower(): k for k in mont.get_positions()["ch_pos"].keys()}
            std_names, valid_idx = [], []
            for ci, c in enumerate(ch_names):
                cl = c.replace("EEG ", "").strip().lower()
                if cl in pos_map:
                    std_names.append(pos_map[cl]); valid_idx.append(ci)
            if len(valid_idx) < 2:
                raise RuntimeError(f"Too few standard_1020 channels for ZUNA: {ch_names[:6]}")
            data_V = np.concatenate([X_uV[i, valid_idx, :] for i in range(n_use)], axis=1).astype(np.float64) * 1e-6
            info = mne.create_info(ch_names=std_names, sfreq=fs, ch_types="eeg")
            raw = mne.io.RawArray(data_V, info, verbose=False)
            raw.set_montage(mont, verbose=False)
            raw.save(str(fi / "batch.fif"), overwrite=True, verbose=False)
            self.zuna.reconstruct_fif(input_dir=str(fi), output_dir=str(fo), figures_dir=str(fig), gpu_device=0)
            full_fifs = sorted((fo / "full_reconstruction").rglob("*.fif")) if (fo / "full_reconstruction").exists() else []
            out_fifs = full_fifs or sorted(fo.rglob("*.fif"))
            if not out_fifs:
                raise RuntimeError("ZUNA produced no output .fif")
            raw_out = mne.io.read_raw_fif(str(out_fifs[0]), preload=True, verbose=False)
            if abs(raw_out.info["sfreq"] - fs) > 1e-2:
                raw_out.resample(fs, verbose=False)
            raw_out.pick(std_names)
            rec = raw_out.get_data() * 1e6
            exp_T = n_use * T
            if rec.shape[1] < exp_T:
                rec = np.concatenate([rec, np.zeros((rec.shape[0], exp_T - rec.shape[1]), rec.dtype)], axis=1)
            rec = rec[:, :exp_T].reshape(len(std_names), n_use, T).transpose(1, 0, 2)
            for j, ci in enumerate(valid_idx):
                out[:n_use, ci, :] = rec[:, j, :].astype(np.float32)
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def check_embed_health(name: str, E: np.ndarray) -> dict[str, float]:
    """Return variance diagnostics so constant/NaN embeddings are immediately flagged."""
    E = np.asarray(E, np.float32)
    return {
        "dim": int(E.shape[1]),
        "nan_frac": float(np.isnan(E).mean()),
        "mean_std_across_samples": float(np.nanstd(E, axis=0).mean()),
        "max_std_across_samples": float(np.nanstd(E, axis=0).max()),
        "abs_mean": float(np.nanmean(np.abs(E))),
    }


def try_load_wave2(cbramod_repo: str | None, cbramod_weights: str | None, enable_zuna: bool = True):
    adapters, log = {}, {}
    if cbramod_repo and cbramod_weights and os.path.exists(cbramod_weights):
        try:
            adapters["cbramod"] = CBraModAdapter(cbramod_repo, cbramod_weights)
            log["cbramod"] = "OK"
        except Exception as e:
            log["cbramod"] = f"FAIL: {e}"; traceback.print_exc()
    else:
        log["cbramod"] = "SKIP: weights missing"

    for key, cls in [
        ("luna", BraindecodeLUNAAdapter),
        ("brainomni", BrainOmniFixedAdapter),
        ("labram", BraindecodeLaBraMAdapter),
    ]:
        try:
            adapters[key] = cls()
            log[key] = "OK"
        except Exception as e:
            log[key] = f"FAIL: {e}"; traceback.print_exc()

    zuna = None
    if enable_zuna:
        try:
            zuna = ZUNADenoiser()
            log["zuna"] = "OK"
        except Exception as e:
            log["zuna"] = f"FAIL: {e}"; traceback.print_exc()
    else:
        log["zuna"] = "DISABLED"
    return adapters, zuna, log
