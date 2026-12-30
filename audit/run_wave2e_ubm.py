"""Wave 2e (Py 3.12 isolated venv): Meta FAIR Universal Brain Model (UBM, facebook/universal-brain-base, 113k hrs, ungated!).

Runs the exact same audit protocol as Wave 2b/2c/2d:
  - 3 datasets: BCI IV 2a (22-ch), BCI IV 2b (3-ch wearable-like), BNCI013 (64-ch ErrP)
  - 9 perturbations: clean, hpf_0.5_vs_1.0, hpf_0.5_vs_0.8, zscore_hpf_0.5_vs_1.0, lpf_40_vs_35,
    scale_1.08, notch_20, causal_vs_zerophase, hpf_on_mubeta
  - Partial-skew dose-response curves (p=0.50..1.00) on bci2a & bci2b
  - W2_3 band-specific identity vs task decomposition (full, slow 0.5-3 Hz, mubeta 8-30 Hz)
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, eval_cv_probe, eval_linear_probe, notch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def causal_bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def zscore_trial(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return ((x - mu) / (sd + eps)).astype(np.float32)


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], np.float64)
    if len(arr) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return [float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def agg_sri(a_skew: float, a_clean: float, chance: float = 0.5) -> float:
    d = a_skew - chance
    return float((a_skew - a_clean) / d) if abs(d) > 1e-6 else float("nan")


def load_ds(root: Path, name: str, max_subj: int | None = None):
    d = root / name
    m = json.loads((d / "manifest.json").read_text())
    subjs = m["subjects"][:max_subj] if max_subj else m["subjects"]
    out = {}
    for s in subjs:
        p1, p2 = d / f"sub{s:02d}_s1.npz", d / f"sub{s:02d}_s2.npz"
        if p1.exists() and p2.exists():
            a, b = np.load(p1, allow_pickle=True), np.load(p2, allow_pickle=True)
            out[s] = ((a["X"], a["y"], [str(c) for c in a["ch"]]), (b["X"], b["y"], [str(c) for c in b["ch"]]))
    return out


def inject_pair(x: np.ndarray, y: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    m = (y == 1)
    if kind == "clean":
        c = bandpass(x, 200.0, 0.5, 40.0)
        return c, c
    if kind == "hpf_0.5_vs_1.0":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = bandpass(x[m], 200.0, 1.0, 40.0)
        return s, c
    if kind == "hpf_0.5_vs_0.8":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = bandpass(x[m], 200.0, 0.8, 40.0)
        return s, c
    if kind == "zscore_hpf_0.5_vs_1.0":
        c = zscore_trial(bandpass(x, 200.0, 0.5, 40.0))
        s = bandpass(x, 200.0, 0.5, 40.0); s[m] = bandpass(x[m], 200.0, 1.0, 40.0)
        return zscore_trial(s), c
    if kind == "lpf_40_vs_35":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = bandpass(x[m], 200.0, 0.5, 35.0)
        return s, c
    if kind == "scale_1.08":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = s[m] * 1.08
        return s, c
    if kind == "notch_20":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = notch(s[m], 200.0, 20.0, q=30.0)
        return s, c
    if kind == "causal_vs_zerophase":
        c = bandpass(x, 200.0, 0.5, 40.0)
        s = c.copy(); s[m] = causal_bandpass(x[m], 200.0, 0.5, 40.0)
        return s, c
    if kind == "hpf_on_mubeta":
        c = bandpass(x, 200.0, 8.0, 30.0)
        s = c.copy(); s[m] = bandpass(s[m], 200.0, 1.0, 40.0)
        return s, c
    raise ValueError(kind)


class MetaUBMAdapter:
    """Meta FAIR Universal Brain Model (facebook/universal-brain-base, 113k hrs, 5 modalities)."""
    def __init__(self, tag: str = "base"):
        import torch
        # Disable ONLY buggy AMI cuDNN (fixes F.conv1d), keep FLASH_ATTENTION ON for varlen_attn!
        torch.backends.cudnn.enabled = False
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        from universal_brain import load_encoder, load_processor
        self.tag = tag
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = load_processor(tag, device="eeg")
        self.encoder = load_encoder(tag, device="eeg").to(self.dev)
        self.encoder.eval()
        self._info_cache: dict[tuple[str, ...], object] = {}

    def _get_info(self, ch_names: list[str], fs: float):
        import mne
        mne.set_log_level("ERROR")
        key = (tuple(ch_names), int(round(fs)))
        if key not in self._info_cache:
            std = [c.replace("EEG ", "").strip() for c in ch_names]
            info = mne.create_info(ch_names=std, sfreq=fs, ch_types="eeg")
            for mont_name in ("colin27_1020", "standard_1020"):
                try:
                    info.set_montage(mont_name, on_missing="ignore", verbose=False)
                    break
                except Exception:
                    continue
            self._info_cache[key] = info
        return self._info_cache[key]

    def embed(self, X_uV: np.ndarray, ch_names: list[str], fs: float = 200.0, batch: int = 32) -> np.ndarray:
        import mne, torch
        mne.set_log_level("ERROR")
        N, C, T = X_uV.shape
        dur = float(T) / float(fs)
        # Concatenate all epochs into one continuous RawArray in Volts (1e-6 * uV).
        # Meta UBM's neuralset processor runs a 0.1 Hz FIR (~33 s filter length), so pad
        # short concatenated arrays to >= 40 s using reflection to avoid edge ValueError!
        data_V = np.transpose(X_uV, (1, 0, 2)).reshape(C, N * T).astype(np.float64) * 1e-6
        min_len = int(fs * 42.0)
        if data_V.shape[1] < min_len:
            reps = int(np.ceil(min_len / max(data_V.shape[1], 1)))
            pad = np.concatenate([data_V, data_V[:, ::-1]] * reps, axis=1)[:, :min_len - data_V.shape[1]]
            data_V = np.concatenate([data_V, pad], axis=1)
        else:
            data_V = np.concatenate([data_V, np.zeros((C, int(fs * 0.2)), dtype=np.float64)], axis=1)
        info = self._get_info(ch_names, fs)
        raw = mne.io.RawArray(data_V, info, verbose=False)
        starts = [i * dur for i in range(N)]
        inputs = self.processor(raw, starts=starts, duration=dur)
        # Slice batched dict of tensors along dim 0
        outs = []
        with torch.no_grad():
            for i in range(0, N, batch):
                bi = {}
                for k, v in inputs.items():
                    if torch.is_tensor(v):
                        sl = v[i:i + batch] if v.shape[0] == N else v
                        bi[k] = sl.to(self.dev)
                    else:
                        bi[k] = v
                tok = self.encoder(**bi)
                if isinstance(tok, (tuple, list)):
                    tok = tok[0]
                elif isinstance(tok, dict):
                    tok = tok.get("tokens", next(iter(tok.values())))
                if tok.ndim >= 3:
                    emb = tok.mean(dim=1)
                else:
                    emb = tok
                outs.append(emb.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_s = 2 if args.smoke else None

    log(f"Loading Meta UBM ({args.tag}) ...")
    try:
        ubm = MetaUBMAdapter(args.tag)
        log(f"Meta UBM ({args.tag}) LOADED OK on {ubm.dev}")
    except Exception as e:
        log(f"Meta UBM ({args.tag}) FAIL: {e}")
        traceback.print_exc()
        save_json(out / "wave2e_ubm_results.json", {"error": str(e), "tag": args.tag})
        log("WAVE2E_UBM_FAIL")
        return

    res: dict = {"tag": args.tag, "smoke": args.smoke, "health": {}, "datasets": {}, "curves": {}, "identity_bands": {}}

    # 1. Full 3-dataset audit (9 perturbations including in-band controls!)
    skews = [
        "clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "zscore_hpf_0.5_vs_1.0",
        "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase", "hpf_on_mubeta",
    ]
    for dname, crop_T, bin_fn in [
        ("bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("bci2b", 400, lambda y: y.astype(np.int64)),
        ("bnci013", 200, lambda y: y.astype(np.int64)),
    ]:
        log(f"=== UBM AUDIT {dname} ===")
        data = load_ds(root, dname, max_s)
        s0 = sorted(data.keys())[0]
        (X0, _, ch0), _ = data[s0]
        E0 = ubm.embed(bandpass(X0[:8, :, :crop_T], 200.0, 0.5, 40.0), ch0, fs=200.0)
        hs = {
            "dim": int(E0.shape[1]),
            "nan_frac": float(np.isnan(E0).mean()),
            "mean_std_across_samples": float(np.nanstd(E0, axis=0).mean()),
            "abs_mean": float(np.nanmean(np.abs(E0))),
        }
        res["health"][dname] = hs
        log(f"HEALTH ubm|{dname}: {hs}")

        bag: dict[tuple[str, str], list[float]] = {}
        for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
            yb1, yb2 = bin_fn(y1), bin_fn(y2)
            X1c, X2c = X1[:, :, :crop_T], X2[:, :, :crop_T]
            for sk in skews:
                A1, _ = inject_pair(X1c, yb1, sk)
                A2s, A2c = inject_pair(X2c, yb2, sk)
                E1 = ubm.embed(A1, ch, fs=200.0)
                E2s = ubm.embed(A2s, ch, fs=200.0)
                E2c = ubm.embed(A2c, ch, fs=200.0)
                bag.setdefault((sk, "skew"), []).append(eval_linear_probe(E1, yb1, E2s, yb2)["auroc"])
                bag.setdefault((sk, "clean"), []).append(eval_linear_probe(E1, yb1, E2c, yb2)["auroc"])
            log(f"  ubm {dname} sub{s} done")

        dres = {}
        for sk in skews:
            sm = bootstrap_ci(bag[(sk, "skew")])
            cl = bootstrap_ci(bag[(sk, "clean")])
            dres[sk] = {
                "auroc_skew": sm[0], "skew_ci95": sm[1:],
                "auroc_eval_clean": cl[0], "clean_ci95": cl[1:],
                "delta": sm[0] - cl[0],
                "agg_sri": agg_sri(sm[0], cl[0]),
            }
        log(f"SUMMARY UBM {dname}: " + " | ".join(
            f"{sk}={dres[sk]['auroc_skew']:.3f}->{dres[sk]['auroc_eval_clean']:.3f}"
            for sk in ("clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase", "hpf_on_mubeta")
        ))
        res["datasets"][dname] = dres
        save_json(out / "wave2e_ubm_results.json", res)

    # 2. Partial-skew curves (bci2a + bci2b)
    ps = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    for dname, crop_T, bin_fn in [
        ("bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("bci2b", 400, lambda y: y.astype(np.int64)),
    ]:
        log(f"=== UBM CURVE {dname} ===")
        data = load_ds(root, dname, max_s)
        bag_c: dict[tuple[float, str], list[float]] = {}
        for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
            yb1, yb2 = bin_fn(y1), bin_fn(y2)
            F1_05 = ubm.embed(bandpass(X1[:, :, :crop_T], 200.0, 0.5, 40.0), ch, fs=200.0)
            F1_10 = ubm.embed(bandpass(X1[:, :, :crop_T], 200.0, 1.0, 40.0), ch, fs=200.0)
            F2_05 = ubm.embed(bandpass(X2[:, :, :crop_T], 200.0, 0.5, 40.0), ch, fs=200.0)
            F2_10 = ubm.embed(bandpass(X2[:, :, :crop_T], 200.0, 1.0, 40.0), ch, fs=200.0)
            for p in ps:
                r1, r2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
                d1, d2 = r1.random(len(yb1)), r2.random(len(yb2))
                m1 = np.where(yb1 == 1, d1 < p, d1 < (1.0 - p))
                m2s = np.where(yb2 == 1, d2 < p, d2 < (1.0 - p))
                m2r = np.where(yb2 == 1, d2 < (1.0 - p), d2 < p)
                F1m = np.where(m1[:, None], F1_10, F1_05)
                F2s = np.where(m2s[:, None], F2_10, F2_05)
                F2r = np.where(m2r[:, None], F2_10, F2_05)
                bag_c.setdefault((p, "same"), []).append(eval_linear_probe(F1m, yb1, F2s, yb2)["auroc"])
                bag_c.setdefault((p, "clean"), []).append(eval_linear_probe(F1m, yb1, F2_05, yb2)["auroc"])
                bag_c.setdefault((p, "rev"), []).append(eval_linear_probe(F1m, yb1, F2r, yb2)["auroc"])
            log(f"  ubm curve {dname} sub{s} done")
        cres = {}
        for p in ps:
            sm, cl, rv = bootstrap_ci(bag_c[(p, "same")]), bootstrap_ci(bag_c[(p, "clean")]), bootstrap_ci(bag_c[(p, "rev")])
            cres[f"p={p:.2f}"] = {
                "same": sm[0], "same_ci95": sm[1:],
                "clean": cl[0], "clean_ci95": cl[1:],
                "rev": rv[0], "rev_ci95": rv[1:],
                "flip_gap_same_minus_rev": sm[0] - rv[0],
            }
        log(f"CURVE UBM {dname}: " + " | ".join(f"p={p:.1f} {cres[f'p={p:.2f}']['same']:.3f}/{cres[f'p={p:.2f}']['rev']:.3f}" for p in ps))
        res["curves"][dname] = cres
        save_json(out / "wave2e_ubm_results.json", res)

    # 3. W2_3 Band decomposition
    log("=== UBM W2_3 BAND DECOMPOSITION (bci2a) ===")
    data = load_ds(root, "bci2a", max_s)
    for bname, (lo, hi) in [("full_0.5_40", (0.5, 40.0)), ("slow_0.5_3", (0.5, 3.0)), ("mubeta_8_30", (8.0, 30.0))]:
        F1s, y1s, s1s, F2s, y2s, s2s = [], [], [], [], [], []
        for s in sorted(data.keys()):
            (X1, y1, ch), (X2, y2, _) = data[s]
            F1s.append(ubm.embed(bandpass(X1[:, :, :400], 200.0, lo, hi), ch, fs=200.0))
            F2s.append(ubm.embed(bandpass(X2[:, :, :400], 200.0, lo, hi), ch, fs=200.0))
            y1s.append(y1); s1s.append(np.full(len(y1), s))
            y2s.append(y2); s2s.append(np.full(len(y2), s))
        F1, y1, s1 = np.concatenate(F1s), np.concatenate(y1s), np.concatenate(s1s)
        F2, y2, s2 = np.concatenate(F2s), np.concatenate(y2s), np.concatenate(s2s)
        id_w = eval_cv_probe(F1, s1, n_splits=5)["acc"]
        id_x = eval_linear_probe(F1, s1, F2, s2)["acc"]
        Fa, ya, sa = np.concatenate([F1, F2]), np.concatenate([y1, y2]), np.concatenate([s1, s2])
        ct = [eval_linear_probe(Fa[sa != sid], ya[sa != sid], Fa[sa == sid], ya[sa == sid])["acc"] for sid in np.unique(sa)]
        res["identity_bands"][bname] = {"id_within": float(id_w), "id_xsess": float(id_x), "task_cross": float(np.mean(ct))}
        log(f"ID UBM {bname}: id_w={id_w:.3f} id_x={id_x:.3f} task_x={np.mean(ct):.3f}")
        save_json(out / "wave2e_ubm_results.json", res)

    (out / "WAVE2E_UBM_SUMMARY.md").write_text("# Wave 2e Meta UBM Summary\n\n```json\n" + json.dumps(res, indent=2)[:12000] + "\n```\n")
    log("WAVE2E_UBM_DONE")


if __name__ == "__main__":
    main()
