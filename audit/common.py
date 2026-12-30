"""Shared signal-processing, trap-injection, baseline, and evaluation helpers for eeg-fm-audit."""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt, resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]


def resample_to(x: np.ndarray, fs_in: float, fs_out: float = 200.0) -> np.ndarray:
    """Resample (..., T) signal from fs_in to fs_out using polyphase filtering."""
    if abs(fs_in - fs_out) < 1e-6:
        return x.astype(np.float32, copy=False)
    from math import gcd
    fi, fo = int(round(fs_in)), int(round(fs_out))
    g = gcd(fi, fo)
    return resample_poly(x, fo // g, fi // g, axis=-1).astype(np.float32)


def bandpass(x: np.ndarray, fs: float, lo: float | None, hi: float | None, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth filter along last axis."""
    if lo is not None and hi is not None:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    elif lo is not None:
        sos = butter(order, lo, btype="highpass", fs=fs, output="sos")
    elif hi is not None:
        sos = butter(order, hi, btype="lowpass", fs=fs, output="sos")
    else:
        return x.astype(np.float32, copy=True)
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def notch(x: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    if freq >= fs / 2.0:
        return x.astype(np.float32, copy=True)
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, x.astype(np.float64), axis=-1).astype(np.float32)


def car_then_slice(x: np.ndarray, idx: list[int]) -> np.ndarray:
    """TRAP (P1): global CAR across all channels FIRST, then slice subset."""
    x_car = x - x.mean(axis=-2, keepdims=True)
    return x_car[..., idx, :].astype(np.float32)


def slice_then_local_reref(x: np.ndarray, idx: list[int]) -> np.ndarray:
    """CLEAN (P1): slice subset FIRST, then re-reference ONLY to subset mean."""
    sub = x[..., idx, :]
    return (sub - sub.mean(axis=-2, keepdims=True)).astype(np.float32)


def apply_pipeline_skew(x: np.ndarray, y: np.ndarray, fs: float, kind: str, target_classes: tuple[int, ...] = (1, 3)) -> np.ndarray:
    """Inject realistic subtle class-correlated preprocessing skew into (N, C, T)."""
    out = x.astype(np.float32, copy=True)
    mask = np.isin(y, list(target_classes))
    if kind == "clean":
        return bandpass(out, fs, 0.5, 40.0)
    if kind == "hpf_skew":
        out[~mask] = bandpass(out[~mask], fs, 0.5, 40.0)
        out[mask] = bandpass(out[mask], fs, 1.0, 40.0)
        return out
    if kind == "scale_skew":
        out = bandpass(out, fs, 0.5, 40.0)
        out[mask] = out[mask] * 1.08
        return out
    if kind == "notch_skew":
        out = bandpass(out, fs, 0.5, 40.0)
        out[mask] = notch(out[mask], fs, 50.0, q=30.0)
        return out
    raise ValueError(f"Unknown skew kind: {kind}")


def log_bandpower_feats(x: np.ndarray, fs: float, bands: list[tuple[float, float]] = BANDS) -> np.ndarray:
    """Fast FFT log band power per channel for (N, C, T) -> (N, C * len(bands))."""
    N, C, T = x.shape
    win = np.hanning(T).astype(np.float32)
    spec = np.fft.rfft(x * win, axis=-1)
    psd = (spec.real ** 2 + spec.imag ** 2) / (np.sum(win ** 2) + 1e-12)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    feats = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        if not np.any(m):
            feats.append(np.zeros((N, C), np.float32))
        else:
            feats.append(np.log(psd[..., m].mean(axis=-1) + 1e-12).astype(np.float32))
    return np.concatenate(feats, axis=1)


def band_ratio_stats(x: np.ndarray, fs: float) -> dict[str, float]:
    """Quick spectral summary (alpha 8-12, emg 20-45, delta 0.5-4) for ZUNA denoising audit."""
    N, C, T = x.shape
    win = np.hanning(T).astype(np.float32)
    spec = np.fft.rfft(x * win, axis=-1)
    psd = (spec.real ** 2 + spec.imag ** 2) / (np.sum(win ** 2) + 1e-12)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    out = {}
    for name, lo, hi in [("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("beta", 13.0, 30.0), ("emg", 20.0, 45.0)]:
        m = (freqs >= lo) & (freqs < hi)
        out[name] = float(np.mean(psd[..., m])) if np.any(m) else float("nan")
    return out


def eval_linear_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, c: float = 0.2) -> dict[str, float]:
    """Standardized logistic regression returning acc and (binary) auroc."""
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    out = {"acc": float(accuracy_score(y_te, pred))}
    if len(np.unique(y_te)) == 2 and len(np.unique(y_tr)) == 2:
        out["auroc"] = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
    return out


def eval_riemann(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict[str, float]:
    """Riemannian covariance + TangentSpace + LR baseline (gracefully handles rank deficiency)."""
    try:
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        cov = Covariances(estimator="oas")
        C_tr = cov.fit_transform(X_tr.astype(np.float64))
        C_te = cov.transform(X_te.astype(np.float64))
        # Regularize slightly to stay SPD even after CAR/local reref
        eps = 1e-6 * np.mean(np.trace(C_tr, axis1=-2, axis2=-1))
        eye = np.eye(X_tr.shape[1])[None, :, :]
        C_tr = C_tr + eps * eye
        C_te = C_te + eps * eye
        ts = TangentSpace(metric="riemann").fit(C_tr)
        return eval_linear_probe(ts.transform(C_tr), y_tr, ts.transform(C_te), y_te, c=1.0)
    except Exception as e:
        return {"acc": float("nan"), "auroc": float("nan"), "err": str(e)}


def eval_cv_probe(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0) -> dict[str, float]:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, aucs = [], []
    is_bin = len(np.unique(y)) == 2
    for tr, te in skf.split(X, y):
        r = eval_linear_probe(X[tr], y[tr], X[te], y[te])
        accs.append(r["acc"])
        if is_bin and "auroc" in r:
            aucs.append(r["auroc"])
    out = {"acc": float(np.mean(accs))}
    if aucs:
        out["auroc"] = float(np.mean(aucs))
    return out


def shortcut_reliance_index(score_trap: float, score_clean: float, chance: float) -> float:
    denom = score_trap - chance
    if abs(denom) < 1e-6:
        return float("nan")
    return float((score_trap - score_clean) / denom)
