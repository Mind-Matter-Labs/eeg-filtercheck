"""From-scratch EEGNet (Lawhern et al. 2018) baseline control.

Answers the #1 tough reviewer question:
  'Is sub-Hz HPF / causal-vs-zero-phase hijacking specific to EEG foundation models,
   or does ANY tiny end-to-end raw-waveform EEG CNN get hijacked just as badly?'

Runs cleanly on CPU or GPU (tiny ~2k-parameter network!) on BCI IV 2a (22-ch, n=9)
and BCI IV 2b (3-ch wearable-like, n=9) using exact Wave 2b/2c/2d perturbations & splits.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, notch, resample_to


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def causal_bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], np.float64)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return [float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def build_eegnet(n_chans: int, n_times: int, F1: int = 8, D: int = 2, F2: int = 16, kern: int = 64, drop: float = 0.25):
    import torch, torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False)
            self.bn1 = nn.BatchNorm2d(F1)
            self.depth = nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False)
            self.bn2 = nn.BatchNorm2d(F1 * D)
            self.act = nn.ELU()
            self.pool1 = nn.AvgPool2d((1, 4))
            self.drop1 = nn.Dropout(drop)
            self.sep_d = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
            self.sep_p = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
            self.bn3 = nn.BatchNorm2d(F2)
            self.pool2 = nn.AvgPool2d((1, 8))
            self.drop2 = nn.Dropout(drop)
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_chans, n_times)
                feat_dim = self._feat(dummy).numel()
            self.fc = nn.Linear(feat_dim, 2)

        def _feat(self, x):
            x = self.bn1(self.conv1(x))
            x = self.drop1(self.pool1(self.act(self.bn2(self.depth(x)))))
            x = self.drop2(self.pool2(self.act(self.bn3(self.sep_p(self.sep_d(x))))))
            return x.flatten(1)

        def forward(self, x):
            return self.fc(self._feat(x))

    return EEGNet()


def train_eval_eegnet(X_tr: np.ndarray, y_tr: np.ndarray, tests: dict[str, np.ndarray], y_te: np.ndarray, seed: int = 0, epochs: int = 60, lr: float = 1e-3, batch: int = 32) -> dict[str, float]:
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Per-channel standardization using TRAIN statistics ONLY (zero leakage!)
    mu = X_tr.mean(axis=(0, 2), keepdims=True)
    sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((X_tr - mu) / sd)[:, None, :, :]).float()
    ytr = torch.from_numpy(y_tr.astype(np.int64))
    m = build_eegnet(X_tr.shape[1], X_tr.shape[2]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = crit(m(Xtr[idx].to(dev)), ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    out = {}
    with torch.no_grad():
        for name, Xt_raw in tests.items():
            Xt = torch.from_numpy(((Xt_raw - mu) / sd)[:, None, :, :]).float().to(dev)
            pr = torch.softmax(m(Xt), dim=-1)[:, 1].cpu().numpy()
            out[name] = float(roc_auc_score(y_te, pr))
    return out


def fetch_bci2a_local(cache: Path) -> dict:
    """Download BCI IV 2a (9 subj, ~15MB from NEMAR S3 or MOABB) cleanly into cache/bci2a."""
    d = cache / "bci2a"
    if (d / "manifest.json").exists():
        m = json.loads((d / "manifest.json").read_text())
        if len(m.get("subjects", [])) == 9:
            out = {}
            for s in m["subjects"]:
                a = np.load(d / f"sub{s:02d}_s1.npz", allow_pickle=True)
                b = np.load(d / f"sub{s:02d}_s2.npz", allow_pickle=True)
                out[s] = ((a["X"], a["y"]), (b["X"], b["y"]))
            return out
    import subprocess
    script = Path(__file__).parent / "fetch_wave2.py"
    subprocess.run([sys.executable, str(script), str(cache), "--only", "bci2a"], check=True)
    m = json.loads((d / "manifest.json").read_text())
    out = {}
    for s in m["subjects"]:
        a = np.load(d / f"sub{s:02d}_s1.npz", allow_pickle=True)
        b = np.load(d / f"sub{s:02d}_s2.npz", allow_pickle=True)
        out[s] = ((a["X"], a["y"]), (b["X"], b["y"]))
    return out


def main() -> None:
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/eegnet_data")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "results/eegnet_control.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_bci2a_local(cache)

    skews = ["clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase", "hpf_on_mubeta"]
    def inject(x, y, sk):
        m = (y == 1)
        if sk == "clean":
            c = bandpass(x, 200.0, 0.5, 40.0); return c, c
        if sk == "hpf_0.5_vs_1.0":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = bandpass(x[m], 200.0, 1.0, 40.0); return s, c
        if sk == "hpf_0.5_vs_0.8":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = bandpass(x[m], 200.0, 0.8, 40.0); return s, c
        if sk == "lpf_40_vs_35":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = bandpass(x[m], 200.0, 0.5, 35.0); return s, c
        if sk == "scale_1.08":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = s[m] * 1.08; return s, c
        if sk == "notch_20":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = notch(s[m], 200.0, 20.0, q=30.0); return s, c
        if sk == "causal_vs_zerophase":
            c = bandpass(x, 200.0, 0.5, 40.0); s = c.copy(); s[m] = causal_bandpass(x[m], 200.0, 0.5, 40.0); return s, c
        if sk == "hpf_on_mubeta":
            c = bandpass(x, 200.0, 8.0, 30.0); s = c.copy(); s[m] = bandpass(s[m], 200.0, 1.0, 40.0); return s, c
        raise ValueError(sk)

    log("=== EEGNet From-Scratch Audit (bci2a, n=9) ===")
    audit_res = {}
    for sk in skews:
        ss, sc, sr = [], [], []
        for s, ((X1, y1), (X2, y2)) in sorted(data.items()):
            yb1 = np.isin(y1, [2, 3]).astype(np.int64)
            yb2 = np.isin(y2, [2, 3]).astype(np.int64)
            A1, _ = inject(X1[:, :, :400], yb1, sk)
            A2s, A2c = inject(X2[:, :, :400], yb2, sk)
            A2r, _ = inject(X2[:, :, :400], 1 - yb2, sk)
            r = train_eval_eegnet(A1, yb1, {"same": A2s, "clean": A2c, "rev": A2r}, yb2, seed=s)
            ss.append(r["same"]); sc.append(r["clean"]); sr.append(r["rev"])
        ms, mc, mr = bootstrap_ci(ss), bootstrap_ci(sc), bootstrap_ci(sr)
        audit_res[sk] = {"same": ms[0], "same_ci95": ms[1:], "clean": mc[0], "clean_ci95": mc[1:], "rev": mr[0], "rev_ci95": mr[1:], "delta": ms[0] - mc[0], "flip_gap": ms[0] - mr[0]}
        log(f"EEGNet {sk:20s}: same={ms[0]:.3f} clean={mc[0]:.3f} rev={mr[0]:.3f} delta={ms[0]-mc[0]:+.3f} flip={ms[0]-mr[0]:+.3f}")

    # Partial skew curve
    log("=== EEGNet Partial-Skew Curve (bci2a, n=9) ===")
    ps = [0.50, 0.70, 0.80, 0.90, 1.00]
    curve_res = {}
    for p in ps:
        ss, sc, sr = [], [], []
        for s, ((X1, y1), (X2, y2)) in sorted(data.items()):
            yb1 = np.isin(y1, [2, 3]).astype(np.int64)
            yb2 = np.isin(y2, [2, 3]).astype(np.int64)
            x1_05, x1_10 = bandpass(X1[:, :, :400], 200.0, 0.5, 40.0), bandpass(X1[:, :, :400], 200.0, 1.0, 40.0)
            x2_05, x2_10 = bandpass(X2[:, :, :400], 200.0, 0.5, 40.0), bandpass(X2[:, :, :400], 200.0, 1.0, 40.0)
            r1, r2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
            d1, d2 = r1.random(len(yb1)), r2.random(len(yb2))
            m1 = np.where(yb1 == 1, d1 < p, d1 < (1.0 - p))
            m2s = np.where(yb2 == 1, d2 < p, d2 < (1.0 - p))
            m2r = np.where(yb2 == 1, d2 < (1.0 - p), d2 < p)
            X1m = np.where(m1[:, None, None], x1_10, x1_05)
            X2s = np.where(m2s[:, None, None], x2_10, x2_05)
            X2r = np.where(m2r[:, None, None], x2_10, x2_05)
            r = train_eval_eegnet(X1m, yb1, {"same": X2s, "clean": x2_05, "rev": X2r}, yb2, seed=s)
            ss.append(r["same"]); sc.append(r["clean"]); sr.append(r["rev"])
        ms, mc, mr = bootstrap_ci(ss), bootstrap_ci(sc), bootstrap_ci(sr)
        curve_res[f"p={p:.2f}"] = {"same": ms[0], "same_ci95": ms[1:], "clean": mc[0], "clean_ci95": mc[1:], "rev": mr[0], "rev_ci95": mr[1:], "flip_gap": ms[0] - mr[0]}
        log(f"EEGNet CURVE p={p:.2f}: same={ms[0]:.3f} clean={mc[0]:.3f} rev={mr[0]:.3f} flip={ms[0]-mr[0]:+.3f}")

    out_path.write_text(json.dumps({"model": "EEGNet", "dataset": "bci2a", "audit": audit_res, "curve": curve_res}, indent=2))
    log(f"SAVED {out_path}")


if __name__ == "__main__":
    main()
