"""Wave 2: Cross-architecture, cross-dataset, fine-tuned HPF-fingerprint audit + matched-subset ZUNA + nm001677.

Writes incremental JSON + SUMMARY.md after every sub-study so partial results are never lost.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import (
    bandpass, band_ratio_stats, car_then_slice, eval_cv_probe, eval_linear_probe,
    eval_riemann, log_bandpower_feats, notch, resample_to,
    shortcut_reliance_index, slice_then_local_reref,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def zscore_trial(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    return ((x - mu) / (sd + eps)).astype(np.float32)


def inject_skew(x: np.ndarray, y: np.ndarray, fs: float, kind: str, target_cls: tuple[int, ...] = (1,)) -> np.ndarray:
    out = x.astype(np.float32, copy=True)
    m = np.isin(y, list(target_cls))
    if kind == "clean":
        return bandpass(out, fs, 0.5, 40.0)
    if kind == "hpf_0.5_vs_1.0":
        out[~m] = bandpass(out[~m], fs, 0.5, 40.0)
        out[m] = bandpass(out[m], fs, 1.0, 40.0)
        return out
    if kind == "hpf_0.5_vs_0.8":
        out[~m] = bandpass(out[~m], fs, 0.5, 40.0)
        out[m] = bandpass(out[m], fs, 0.8, 40.0)
        return out
    if kind == "lpf_40_vs_35":
        out[~m] = bandpass(out[~m], fs, 0.5, 40.0)
        out[m] = bandpass(out[m], fs, 0.5, 35.0)
        return out
    if kind == "scale_1.08":
        out = bandpass(out, fs, 0.5, 40.0)
        out[m] = out[m] * 1.08
        return out
    if kind == "zscore_hpf_0.5_vs_1.0":
        out[~m] = bandpass(out[~m], fs, 0.5, 40.0)
        out[m] = bandpass(out[m], fs, 1.0, 40.0)
        return zscore_trial(out)
    if kind == "zscore_clean":
        return zscore_trial(bandpass(out, fs, 0.5, 40.0))
    if kind == "notch_50":
        out = bandpass(out, fs, 0.5, 40.0)
        out[m] = notch(out[m], fs, 50.0, q=30.0)
        return out
    raise ValueError(f"Unknown skew kind: {kind}")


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


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def w2_1_filter_audit(root: Path, adapters: dict, check_health, max_subj: int | None = None) -> dict:
    """W2.1: Multi-FM, multi-dataset filter-fingerprint audit with z-score ablation & CIs."""
    log("=== W2.1: Multi-FM Multi-Dataset Filter-Fingerprint Audit ===")
    datasets = [
        ("bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("bci2b", 400, lambda y: y.astype(np.int64)),
        ("bnci013", 200, lambda y: y.astype(np.int64)),
    ]
    skews = [
        "clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35",
        "scale_1.08", "zscore_clean", "zscore_hpf_0.5_vs_1.0", "notch_50",
    ]
    health = {}
    res = {"health": health, "datasets": {}}

    for dname, crop_T, bin_fn in datasets:
        if not (root / dname / "manifest.json").exists():
            log(f"W2.1 skip {dname}: missing")
            continue
        data = load_ds(root, dname, max_subj)
        bag: dict[tuple[str, str, str], list[float]] = {}
        d_sub = {}
        for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
            yb1, yb2 = bin_fn(y1), bin_fn(y2)
            X1c, X2c = X1[:, :, :crop_T], X2[:, :, :crop_T]
            X2_clean = inject_skew(X2c, yb2, 200.0, "clean")
            X2_zclean = inject_skew(X2c, yb2, 200.0, "zscore_clean")
            sres = {}
            for sk in skews:
                X1s = inject_skew(X1c, yb1, 200.0, sk)
                X2s = inject_skew(X2c, yb2, 200.0, sk)
                X2_eval = X2_zclean if sk.startswith("zscore_") else X2_clean
                # Compact baselines
                F1 = log_bandpower_feats(X1s, 200.0)
                F2s = log_bandpower_feats(X2s, 200.0)
                F2e = log_bandpower_feats(X2_eval, 200.0)
                a_sk = eval_linear_probe(F1, yb1, F2s, yb2)["auroc"]
                a_cl = eval_linear_probe(F1, yb1, F2e, yb2)["auroc"]
                bag.setdefault(("bp_lr", sk, "skew"), []).append(a_sk)
                bag.setdefault(("bp_lr", sk, "eval_clean"), []).append(a_cl)
                sres[f"bp_lr|{sk}"] = [a_sk, a_cl]

                # Riemannian (skip on 64-ch bnci013 slow/huge? No, 16-ch slice or subsample for speed!)
                ch_step = 4 if X1s.shape[1] > 32 else 1
                r_sk = eval_riemann(X1s[:, ::ch_step, ::2], yb1, X2s[:, ::ch_step, ::2], yb2).get("auroc", float("nan"))
                r_cl = eval_riemann(X1s[:, ::ch_step, ::2], yb1, X2_eval[:, ::ch_step, ::2], yb2).get("auroc", float("nan"))
                bag.setdefault(("riemann", sk, "skew"), []).append(r_sk)
                bag.setdefault(("riemann", sk, "eval_clean"), []).append(r_cl)

                for aname, ad in adapters.items():
                    try:
                        # Scale zscore inputs back to ~15 uV scale ONLY for CBraMod/LaBraM? No — test zscore natively!
                        E1 = ad.embed(X1s, ch, fs=200.0)
                        E2s = ad.embed(X2s, ch, fs=200.0)
                        E2e = ad.embed(X2_eval, ch, fs=200.0)
                        hk = f"{aname}|{dname}"
                        if hk not in health and sk == "clean":
                            health[hk] = check_health(hk, E1)
                            log(f"HEALTH {hk}: {health[hk]}")
                        fa_sk = eval_linear_probe(E1, yb1, E2s, yb2)["auroc"]
                        fa_cl = eval_linear_probe(E1, yb1, E2e, yb2)["auroc"]
                    except Exception as e:
                        log(f"W2.1 {dname} {aname} {sk} sub{s} fail: {e}")
                        fa_sk = fa_cl = float("nan")
                    bag.setdefault((aname, sk, "skew"), []).append(fa_sk)
                    bag.setdefault((aname, sk, "eval_clean"), []).append(fa_cl)
                    sres[f"{aname}|{sk}"] = [fa_sk, fa_cl]
            d_sub[str(s)] = sres
            log(f"W2.1 {dname} sub{s} done")

        summary = {}
        for mdl in sorted(set(k[0] for k in bag)):
            summary[mdl] = {}
            for sk in skews:
                vs = bag.get((mdl, sk, "skew"), [])
                vc = bag.get((mdl, sk, "eval_clean"), [])
                ms, ls, hs = bootstrap_ci(vs)
                mc, lc, hc = bootstrap_ci(vc)
                sris = [shortcut_reliance_index(a, b, 0.5) for a, b in zip(vs, vc) if np.isfinite(a) and np.isfinite(b)]
                sm, sl, sh = bootstrap_ci(sris)
                summary[mdl][sk] = {
                    "auroc_skew": ms, "skew_ci95": [ls, hs],
                    "auroc_eval_clean": mc, "clean_ci95": [lc, hc],
                    "sri_mean": sm, "sri_ci95": [sl, sh],
                }
            log(f"W2.1 SUMMARY {dname} {mdl}: " + " | ".join(
                f"{sk}={summary[mdl][sk]['auroc_skew']:.3f}->{summary[mdl][sk]['auroc_eval_clean']:.3f}(SRI={summary[mdl][sk]['sri_mean']:.2f})"
                for sk in ["clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "zscore_hpf_0.5_vs_1.0", "notch_50"]
            ))
        res["datasets"][dname] = {"summary": summary, "subjects": d_sub}
    return res


def w2_2_cbramod_finetune(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    """W2.2: End-to-end fine-tuned CBraMod on BCI IV 2a — does fine-tuning cure or AMPLIFY HPF hijack?"""
    log("=== W2.2: Fine-Tuned CBraMod HPF Hijack Test (BCI IV 2a) ===")
    cb = adapters.get("cbramod")
    if cb is None:
        return {"skipped": True, "reason": "cbramod unavailable"}
    data = load_ds(root, "bci2a", max_subj)
    skews = ["clean", "hpf_0.5_vs_1.0", "zscore_hpf_0.5_vs_1.0", "notch_50"]
    summary = {}
    for sk in skews:
        sk_aucs, cl_aucs, sris = [], [], []
        for s, ((X1, y1, _), (X2, y2, _)) in data.items():
            yb1 = np.isin(y1, [2, 3]).astype(np.int64)
            yb2 = np.isin(y2, [2, 3]).astype(np.int64)
            X1s = inject_skew(X1[:, :, :400], yb1, 200.0, sk)
            X2s = inject_skew(X2[:, :, :400], yb2, 200.0, sk)
            X2_eval = inject_skew(X2[:, :, :400], yb2, 200.0, "zscore_clean" if sk.startswith("zscore_") else "clean")
            # Scale zscore slightly only? No, pass raw zscore to test real pipeline effect!
            out = cb.finetune_eval_binary(X1s, yb1, X2s, yb2, X2_eval, epochs=12, lr=1e-4, seed=s)
            sk_aucs.append(out["auroc_skew"])
            cl_aucs.append(out["auroc_clean"])
            sris.append(shortcut_reliance_index(out["auroc_skew"], out["auroc_clean"], 0.5))
            log(f"W2.2 FT {sk} sub{s}: skew={out['auroc_skew']:.3f} clean={out['auroc_clean']:.3f}")
        ms, ls, hs = bootstrap_ci(sk_aucs)
        mc, lc, hc = bootstrap_ci(cl_aucs)
        sm, sl, sh = bootstrap_ci(sris)
        summary[sk] = {"auroc_skew": ms, "skew_ci95": [ls, hs], "auroc_eval_clean": mc, "clean_ci95": [lc, hc], "sri_mean": sm, "sri_ci95": [sl, sh]}
        log(f"W2.2 SUMMARY {sk}: skew={ms:.3f} -> clean={mc:.3f} SRI={sm:.3f} [{sl:.2f}, {sh:.2f}]")
    return {"summary": summary}


def w2_3_identity_all_fms(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    """W2.3: P3 Identity vs Task across ALL 4 FMs + bp_lr on BCI IV 2a."""
    log("=== W2.3: Identity vs Task Decomposition (All FMs, BCI IV 2a) ===")
    data = load_ds(root, "bci2a", max_subj)
    subjs = sorted(data.keys())
    if len(subjs) < 2:
        return {"skipped": True, "reason": "need >=2 subjects"}
    bands = {"full_0.5_40": (0.5, 40.0), "slow_0.5_3": (0.5, 3.0), "mubeta_8_30": (8.0, 30.0)}
    summary = {}
    for bname, (lo, hi) in bands.items():
        bag: dict[str, dict[str, list]] = {}
        def add(mdl, F1, yy1, F2, yy2, sid):
            d = bag.setdefault(mdl, {"F1": [], "y1": [], "s1": [], "F2": [], "y2": [], "s2": []})
            d["F1"].append(F1); d["y1"].append(yy1); d["s1"].append(np.full(len(yy1), sid))
            d["F2"].append(F2); d["y2"].append(yy2); d["s2"].append(np.full(len(yy2), sid))
        for s in subjs:
            (X1, y1, ch), (X2, y2, _) = data[s]
            X1f = bandpass(X1[:, :, :400], 200.0, lo, hi)
            X2f = bandpass(X2[:, :, :400], 200.0, lo, hi)
            add("bp_lr", log_bandpower_feats(X1f, 200.0), y1, log_bandpower_feats(X2f, 200.0), y2, s)
            for aname, ad in adapters.items():
                try:
                    add(aname, ad.embed(X1f, ch, fs=200.0), y1, ad.embed(X2f, ch, fs=200.0), y2, s)
                except Exception as e:
                    log(f"W2.3 {aname} {bname} sub{s} fail: {e}")
        bres = {}
        for mdl, d in bag.items():
            F1, y1, s1 = np.concatenate(d["F1"]), np.concatenate(d["y1"]), np.concatenate(d["s1"])
            F2, y2, s2 = np.concatenate(d["F2"]), np.concatenate(d["y2"]), np.concatenate(d["s2"])
            id_w = eval_cv_probe(F1, s1, n_splits=5)["acc"]
            id_x = eval_linear_probe(F1, s1, F2, s2)["acc"]
            wt = [eval_linear_probe(F1[s1 == sid], y1[s1 == sid], F2[s2 == sid], y2[s2 == sid])["acc"] for sid in np.unique(s1)]
            Fa, ya, sa = np.concatenate([F1, F2]), np.concatenate([y1, y2]), np.concatenate([s1, s2])
            ct = [eval_linear_probe(Fa[sa != sid], ya[sa != sid], Fa[sa == sid], ya[sa == sid])["acc"] for sid in np.unique(sa)]
            bres[mdl] = {"id_within": float(id_w), "id_xsess": float(id_x), "task_within": float(np.mean(wt)), "task_cross": float(np.mean(ct)), "n_subj": int(len(np.unique(s1)))}
            log(f"W2.3 {bname} {mdl}: id_w={id_w:.3f} id_x={id_x:.3f} task_w={np.mean(wt):.3f} task_x={np.mean(ct):.3f}")
        summary[bname] = bres
    return {"summary": summary}


def w2_4_zuna_matched(root: Path, adapters: dict, zuna) -> dict:
    """W2.4: EXACT MATCHED-SUBSET raw vs ZUNA comparison on P1 (first 120 ep, 6 subj) and P3 (first 48 ep, 3 subj)."""
    if zuna is None:
        return {"skipped": True, "reason": "zuna disabled/unavailable"}
    log("=== W2.4: Matched-Subset ZUNA Audit (P1 + P3) ===")
    out = {"P1_matched120": {}, "P3_matched48": {}}

    # P1 matched 120 epochs
    d1 = load_ds(root, "bnci013")
    want_4 = ["F7", "T7", "F8", "T8"]
    bag1: dict[tuple[str, str], list[float]] = {}
    for s, ((X1, y1, ch), (X2, y2, _)) in d1.items():
        X1f, X2f = bandpass(X1[:120], 200.0, 1.0, 10.0), bandpass(X2[:120], 200.0, 1.0, 10.0)
        yy1, yy2 = y1[:120], y2[:120]
        idx = [i for i, c in enumerate(ch) if c in want_4]
        ch4 = [ch[i] for i in idx]
        raw4 = (slice_then_local_reref(X1f, idx), slice_then_local_reref(X2f, idx))
        try:
            Z1 = zuna.denoise_epochs(raw4[0], ch4, fs=200.0, max_epochs=len(yy1))
            Z2 = zuna.denoise_epochs(raw4[1], ch4, fs=200.0, max_epochs=len(yy2))
            z4 = (Z1, Z2)
        except Exception as e:
            log(f"W2.4 P1 sub{s} ZUNA fail: {e}")
            continue
        for tag, (A, B) in [("raw_matched", raw4), ("zuna_matched", z4)]:
            bag1.setdefault(("bp_lr", tag), []).append(eval_linear_probe(log_bandpower_feats(A, 200.0, [(1,4),(4,8),(8,12)]), yy1, log_bandpower_feats(B, 200.0, [(1,4),(4,8),(8,12)]), yy2)["auroc"])
            bag1.setdefault(("riemann", tag), []).append(eval_riemann(A[:, :, ::4], yy1, B[:, :, ::4], yy2).get("auroc", float("nan")))
            for aname, ad in adapters.items():
                try:
                    bag1.setdefault((aname, tag), []).append(eval_linear_probe(ad.embed(A, ch4, fs=200.0), yy1, ad.embed(B, ch4, fs=200.0), yy2)["auroc"])
                except Exception as e:
                    log(f"W2.4 P1 {aname} {tag} sub{s} fail: {e}")
        log(f"W2.4 P1 matched sub{s} done (raw_std={raw4[0].std():.2f} -> zuna_std={z4[0].std():.2f})")

    for mdl in sorted(set(k[0] for k in bag1)):
        r = bag1.get((mdl, "raw_matched"), [])
        z = bag1.get((mdl, "zuna_matched"), [])
        rm, rl, rh = bootstrap_ci(r)
        zm, zl, zh = bootstrap_ci(z)
        out["P1_matched120"][mdl] = {"raw": rm, "raw_ci": [rl, rh], "zuna": zm, "zuna_ci": [zl, zh], "delta": zm - rm}
        log(f"W2.4 P1 SUMMARY {mdl}: raw={rm:.3f} -> zuna={zm:.3f} (delta={zm-rm:+.3f})")

    # P3 matched 48 epochs (sub 1..3)
    d2 = load_ds(root, "bci2a", max_subj=3)
    raw_cache, z_cache = {}, {}
    for s, ((X1, y1, ch), (X2, y2, _)) in d2.items():
        X1f = bandpass(X1[:48, :, :400], 200.0, 0.5, 40.0)
        X2f = bandpass(X2[:48, :, :400], 200.0, 0.5, 40.0)
        raw_cache[s] = (X1f, y1[:48], X2f, y2[:48], ch)
        try:
            Z1 = zuna.denoise_epochs(X1f, ch, fs=200.0, max_epochs=48)
            Z2 = zuna.denoise_epochs(X2f, ch, fs=200.0, max_epochs=48)
            z_cache[s] = (Z1, y1[:48], Z2, y2[:48], ch)
            log(f"W2.4 P3 sub{s} ZUNA cache OK (raw_std={X1f.std():.2f} -> zuna_std={Z1.std():.2f})")
        except Exception as e:
            log(f"W2.4 P3 sub{s} ZUNA fail: {e}")

    for tag, cache in [("raw_matched48", raw_cache), ("zuna_matched48", z_cache)]:
        if len(cache) < 2:
            continue
        bag: dict[str, dict[str, list]] = {}
        def add(mdl, F1, yy1, F2, yy2, sid):
            d = bag.setdefault(mdl, {"F1": [], "y1": [], "s1": [], "F2": [], "y2": [], "s2": []})
            d["F1"].append(F1); d["y1"].append(yy1); d["s1"].append(np.full(len(yy1), sid))
            d["F2"].append(F2); d["y2"].append(yy2); d["s2"].append(np.full(len(yy2), sid))
        for s, (X1f, y1, X2f, y2, ch) in sorted(cache.items()):
            add("bp_lr", log_bandpower_feats(X1f, 200.0), y1, log_bandpower_feats(X2f, 200.0), y2, s)
            for aname, ad in adapters.items():
                try:
                    add(aname, ad.embed(X1f, ch, fs=200.0), y1, ad.embed(X2f, ch, fs=200.0), y2, s)
                except Exception as e:
                    log(f"W2.4 P3 {aname} {tag} sub{s} fail: {e}")
        tres = {}
        for mdl, d in bag.items():
            F1, y1, s1 = np.concatenate(d["F1"]), np.concatenate(d["y1"]), np.concatenate(d["s1"])
            F2, y2, s2 = np.concatenate(d["F2"]), np.concatenate(d["y2"]), np.concatenate(d["s2"])
            id_w = eval_cv_probe(F1, s1, n_splits=5)["acc"]
            id_x = eval_linear_probe(F1, s1, F2, s2)["acc"]
            Fa, ya, sa = np.concatenate([F1, F2]), np.concatenate([y1, y2]), np.concatenate([s1, s2])
            ct = [eval_linear_probe(Fa[sa != sid], ya[sa != sid], Fa[sa == sid], ya[sa == sid])["acc"] for sid in np.unique(sa)]
            tres[mdl] = {"id_within": float(id_w), "id_xsess": float(id_x), "task_cross": float(np.mean(ct)), "n_subj": int(len(np.unique(s1)))}
            log(f"W2.4 P3 {tag} {mdl}: id_w={id_w:.3f} id_x={id_x:.3f} task_x={np.mean(ct):.3f}")
        out["P3_matched48"][tag] = tres
    return out


def w2_5_nm001677(root: Path, adapters: dict, zuna) -> dict:
    """W2.5: Real 5-device consumer-dry vs research artifact & ZUNA spectral check (nm001677)."""
    log("=== W2.5: Multi-Device Consumer Dry vs Research (nm001677) ===")
    d = root / "nm001677"
    if not (d / "manifest.json").exists():
        return {"skipped": True, "reason": "no manifest"}
    m = json.loads((d / "manifest.json").read_text())
    if m.get("skipped"):
        return {"skipped": True, "reason": m.get("reason", "skipped")}
    import mne
    mne.set_log_level("ERROR")
    files = sorted(list(d.rglob("*.edf")) + list(d.rglob("*.set")) + list(d.rglob("*.vhdr")))
    log(f"nm001677 found {len(files)} recording files")
    if not files:
        return {"skipped": True, "reason": "no readable files"}

    counts, spec_rows = {}, []
    segs = {}  # (dev, label) -> list of (sub, ch, X)
    for fp in files[:120]:
        name = fp.name.lower()
        sub = next((p for p in fp.parts if p.startswith("sub-")), "sub-unk")
        try:
            if fp.suffix == ".edf":
                raw = mne.io.read_raw_edf(str(fp), preload=True, verbose=False)
            elif fp.suffix == ".set":
                raw = mne.io.read_raw_eeglab(str(fp), preload=True, verbose=False)
            else:
                raw = mne.io.read_raw_brainvision(str(fp), preload=True, verbose=False)
            raw.pick("eeg")
            if raw.n_times < int(raw.info["sfreq"] * 4):
                continue
            fs0 = float(raw.info["sfreq"])
            arr = resample_to(raw.get_data() * 1e6, fs0, 200.0)
            arr = bandpass(arr, 200.0, 0.5, 45.0)
            ch = list(raw.ch_names)
            n_ep = min(12, arr.shape[1] // 400)
            if n_ep < 1:
                continue
            X = arr[:, :n_ep * 400].reshape(arr.shape[0], n_ep, 400).transpose(1, 0, 2)
            # Detect device + artifact tag from filename
            dev = next((k for k in ("dsi", "muse", "mindwave", "brainlink", "neuronicle") if k in name), "other")
            tag = "jaw" if ("jaw" in name or "clench" in name or "emg" in name) else (
                  "blink" if ("blink" in name or "eog" in name) else (
                  "move" if ("move" in name or "head" in name or "motion" in name) else "rest"))
            k = f"{dev}|{tag}"
            counts[k] = counts.get(k, 0) + int(len(X))
            segs.setdefault((dev, tag), []).append((sub, ch, X))
            if zuna is not None and dev == "dsi" and len(spec_rows) < 8 and arr.shape[0] >= 8:
                Z = zuna.denoise_epochs(X, ch, fs=200.0, max_epochs=min(6, n_ep))
                b0, b1 = band_ratio_stats(X[:6], 200.0), band_ratio_stats(Z[:6], 200.0)
                spec_rows.append({"file": fp.name, "tag": tag, "after_over_before": {b: b1[b] / (b0[b] + 1e-12) for b in b0}})
        except Exception as e:
            log(f"nm001677 skip {fp.name}: {e}")

    # Artifact-vs-rest AUROC on bp_lr per device (if both rest and artifact present)
    art_eval = {}
    for dev in sorted(set(k[0] for k in segs)):
        rest = segs.get((dev, "rest"), [])
        if not rest:
            continue
        for tag in ("jaw", "blink", "move"):
            art = segs.get((dev, tag), [])
            if not art:
                continue
            # Match channel count
            c0 = rest[0][2].shape[1]
            Xr = np.concatenate([x for _, _, x in rest if x.shape[1] == c0], axis=0)
            Xa = np.concatenate([x for _, _, x in art if x.shape[1] == c0], axis=0)
            if len(Xr) < 10 or len(Xa) < 10:
                continue
            X = np.concatenate([Xr, Xa], axis=0)
            y = np.concatenate([np.zeros(len(Xr)), np.ones(len(Xa))]).astype(int)
            art_eval[f"{dev}|{tag}_vs_rest|bp_lr"] = eval_cv_probe(log_bandpower_feats(X, 200.0), y, n_splits=5)["auroc"]

    return {
        "n_files_total": len(files),
        "sample_files": [f.name for f in files[:20]],
        "epoch_counts": counts,
        "artifact_vs_rest": art_eval,
        "zuna_spectral_check": spec_rows,
    }


def write_summary(out_dir: Path, results: dict) -> None:
    lines = ["# Wave 2 Audit Results", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines += ["## Adapter Load Status", "```json", json.dumps(results.get("adapter_log", {}), indent=2), "```", ""]
    for k in ("W2_1", "W2_2", "W2_3", "W2_4", "W2_5"):
        if k not in results:
            continue
        lines += [f"## {k}", "```json", json.dumps(results[k], indent=2)[:8000], "```", ""]
    (out_dir / "WAVE2_SUMMARY.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phases", default="W2_1,W2_2,W2_3")
    ap.add_argument("--enable_zuna", action="store_true")
    ap.add_argument("--cbramod_repo", default=None)
    ap.add_argument("--cbramod_weights", default=None)
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = set(x.strip() for x in args.phases.split(","))
    max_s = 2 if args.smoke else None

    from wave2_adapters import try_load_wave2, check_embed_health
    adapters, zuna, alog = try_load_wave2(args.cbramod_repo, args.cbramod_weights, enable_zuna=args.enable_zuna)
    log(f"Wave 2 Adapters: {alog}")

    results = {"smoke": args.smoke, "adapter_log": alog}
    save_json(out / "wave2_results.json", results)

    for key, fn in [
        ("W2_1", lambda: w2_1_filter_audit(root, adapters, check_embed_health, max_s)),
        ("W2_2", lambda: w2_2_cbramod_finetune(root, adapters, max_s)),
        ("W2_3", lambda: w2_3_identity_all_fms(root, adapters, max_s)),
        ("W2_4", lambda: w2_4_zuna_matched(root, adapters, zuna)),
        ("W2_5", lambda: w2_5_nm001677(root, adapters, zuna)),
    ]:
        if key not in todo:
            continue
        try:
            results[key] = fn()
        except Exception as e:
            results[key] = {"error": str(e), "trace": traceback.format_exc()[-1000:]}
            log(f"{key} ERROR: {e}")
        save_json(out / "wave2_results.json", results)
        write_summary(out, results)
    log("WAVE2_PROBES_DONE")


if __name__ == "__main__":
    main()
