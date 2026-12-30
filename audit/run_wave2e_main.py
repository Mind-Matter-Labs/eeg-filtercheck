"""Wave 2e (Py 3.11 venv): Audit REVE, EEGPT, BIOT, MIND-EEG across ALL 3 datasets
+ in-band controls + partial-skew curves + W2_3 band decomposition + LUNA >= 1.0 Hz aug fix!

Writes incremental JSON after every sub-study so partial results are never lost.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, eval_cv_probe, eval_linear_probe, log_bandpower_feats, notch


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


def run_audit_suite(root: Path, adapters: dict, check_health, max_subj: int | None = None) -> dict:
    datasets = [
        ("bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("bci2b", 400, lambda y: y.astype(np.int64)),
        ("bnci013", 200, lambda y: y.astype(np.int64)),
    ]
    skews = [
        "clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "zscore_hpf_0.5_vs_1.0",
        "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase", "hpf_on_mubeta",
    ]
    out = {"health": {}, "datasets": {}}
    if not adapters:
        return out
    for dname, crop_T, bin_fn in datasets:
        log(f"=== AUDIT {dname} ===")
        data = load_ds(root, dname, max_subj)
        bag: dict[tuple[str, str, str], list[float]] = {}
        healthy = {}
        for aname, ad in adapters.items():
            s0 = sorted(data.keys())[0]
            (X0, _, ch0), _ = data[s0]
            try:
                E0 = ad.embed(bandpass(X0[:8, :, :crop_T], 200.0, 0.5, 40.0), ch0, fs=200.0)
                hs = check_health(f"{aname}|{dname}", E0)
                out["health"][f"{aname}|{dname}"] = hs
                log(f"HEALTH {aname}|{dname}: {hs}")
                if hs["nan_frac"] > 0.05 or hs["mean_std_across_samples"] < 1e-6:
                    log(f"SKIP {aname}|{dname}: degenerate embedding")
                    continue
                healthy[aname] = ad
            except Exception as e:
                out["health"][f"{aname}|{dname}"] = {"error": str(e)}
                log(f"SKIP {aname}|{dname}: {e}")

        for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
            yb1, yb2 = bin_fn(y1), bin_fn(y2)
            X1c, X2c = X1[:, :, :crop_T], X2[:, :, :crop_T]
            for sk in skews:
                A1, _ = inject_pair(X1c, yb1, sk)
                A2s, A2c = inject_pair(X2c, yb2, sk)
                for aname, ad in healthy.items():
                    try:
                        E1 = ad.embed(A1, ch, fs=200.0)
                        E2s = ad.embed(A2s, ch, fs=200.0)
                        E2c = ad.embed(A2c, ch, fs=200.0)
                        bag.setdefault((aname, sk, "skew"), []).append(eval_linear_probe(E1, yb1, E2s, yb2)["auroc"])
                        bag.setdefault((aname, sk, "clean"), []).append(eval_linear_probe(E1, yb1, E2c, yb2)["auroc"])
                    except Exception as e:
                        log(f"  fail {aname} {dname} {sk} s{s}: {e}")
            log(f"  {dname} sub{s} done")

        dres = {}
        for aname in sorted(set(k[0] for k in bag)):
            dres[aname] = {}
            for sk in skews:
                sm = bootstrap_ci(bag[(aname, sk, "skew")])
                cl = bootstrap_ci(bag[(aname, sk, "clean")])
                dres[aname][sk] = {
                    "auroc_skew": sm[0], "skew_ci95": sm[1:],
                    "auroc_eval_clean": cl[0], "clean_ci95": cl[1:],
                    "delta": sm[0] - cl[0],
                    "agg_sri": agg_sri(sm[0], cl[0]),
                }
            log(f"SUMMARY {dname} {aname}: " + " | ".join(
                f"{sk}={dres[aname][sk]['auroc_skew']:.3f}->{dres[aname][sk]['auroc_eval_clean']:.3f}"
                for sk in ("clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase", "hpf_on_mubeta")
            ))
        out["datasets"][dname] = dres
    return out


def run_partial_curves(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    ps = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    curves = {}
    for dname, crop_T, bin_fn in [
        ("bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("bci2b", 400, lambda y: y.astype(np.int64)),
    ]:
        log(f"=== PARTIAL CURVE {dname} ===")
        data = load_ds(root, dname, max_subj)
        bag: dict[tuple[str, float, str], list[float]] = {}
        for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
            yb1, yb2 = bin_fn(y1), bin_fn(y2)
            X1_05, X1_10 = bandpass(X1[:, :, :crop_T], 200.0, 0.5, 40.0), bandpass(X1[:, :, :crop_T], 200.0, 1.0, 40.0)
            X2_05, X2_10 = bandpass(X2[:, :, :crop_T], 200.0, 0.5, 40.0), bandpass(X2[:, :, :crop_T], 200.0, 1.0, 40.0)
            feats = {}
            for aname, ad in adapters.items():
                try:
                    feats[aname] = (
                        ad.embed(X1_05, ch, fs=200.0), ad.embed(X1_10, ch, fs=200.0),
                        ad.embed(X2_05, ch, fs=200.0), ad.embed(X2_10, ch, fs=200.0),
                    )
                except Exception as e:
                    log(f"  curve skip {aname} {dname} s{s}: {e}")
            for p in ps:
                r1, r2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
                d1, d2 = r1.random(len(yb1)), r2.random(len(yb2))
                m1 = np.where(yb1 == 1, d1 < p, d1 < (1.0 - p))
                m2s = np.where(yb2 == 1, d2 < p, d2 < (1.0 - p))
                m2r = np.where(yb2 == 1, d2 < (1.0 - p), d2 < p)
                for aname, (F1_05, F1_10, F2_05, F2_10) in feats.items():
                    F1m = np.where(m1[:, None], F1_10, F1_05)
                    F2s = np.where(m2s[:, None], F2_10, F2_05)
                    F2r = np.where(m2r[:, None], F2_10, F2_05)
                    bag.setdefault((aname, p, "same"), []).append(eval_linear_probe(F1m, yb1, F2s, yb2)["auroc"])
                    bag.setdefault((aname, p, "clean"), []).append(eval_linear_probe(F1m, yb1, F2_05, yb2)["auroc"])
                    bag.setdefault((aname, p, "rev"), []).append(eval_linear_probe(F1m, yb1, F2r, yb2)["auroc"])
            log(f"  curve {dname} sub{s} done")
        ds_res = {}
        for aname in sorted(set(k[0] for k in bag)):
            ds_res[aname] = {}
            for p in ps:
                sm = bootstrap_ci(bag[(aname, p, "same")])
                cl = bootstrap_ci(bag[(aname, p, "clean")])
                rv = bootstrap_ci(bag[(aname, p, "rev")])
                ds_res[aname][f"p={p:.2f}"] = {
                    "same": sm[0], "same_ci95": sm[1:],
                    "clean": cl[0], "clean_ci95": cl[1:],
                    "rev": rv[0], "rev_ci95": rv[1:],
                    "flip_gap_same_minus_rev": sm[0] - rv[0],
                }
            log(f"CURVE {dname} {aname}: " + " | ".join(
                f"p={p:.1f} {ds_res[aname][f'p={p:.2f}']['same']:.3f}/{ds_res[aname][f'p={p:.2f}']['rev']:.3f}" for p in ps
            ))
        curves[dname] = ds_res
    return curves


def run_identity_bands(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    log("=== W2_3 BAND DECOMPOSITION (bci2a) ===")
    data = load_ds(root, "bci2a", max_subj)
    bands = {"full_0.5_40": (0.5, 40.0), "slow_0.5_3": (0.5, 3.0), "mubeta_8_30": (8.0, 30.0)}
    summary = {}
    for bname, (lo, hi) in bands.items():
        bag: dict[str, dict[str, list]] = {}
        for s in sorted(data.keys()):
            (X1, y1, ch), (X2, y2, _) = data[s]
            X1f = bandpass(X1[:, :, :400], 200.0, lo, hi)
            X2f = bandpass(X2[:, :, :400], 200.0, lo, hi)
            for aname, ad in adapters.items():
                try:
                    E1, E2 = ad.embed(X1f, ch, fs=200.0), ad.embed(X2f, ch, fs=200.0)
                    d = bag.setdefault(aname, {"F1": [], "y1": [], "s1": [], "F2": [], "y2": [], "s2": []})
                    d["F1"].append(E1); d["y1"].append(y1); d["s1"].append(np.full(len(y1), s))
                    d["F2"].append(E2); d["y2"].append(y2); d["s2"].append(np.full(len(y2), s))
                except Exception as e:
                    log(f"  id skip {aname} {bname} s{s}: {e}")
        bres = {}
        for aname, d in bag.items():
            F1, y1, s1 = np.concatenate(d["F1"]), np.concatenate(d["y1"]), np.concatenate(d["s1"])
            F2, y2, s2 = np.concatenate(d["F2"]), np.concatenate(d["y2"]), np.concatenate(d["s2"])
            id_w = eval_cv_probe(F1, s1, n_splits=5)["acc"]
            id_x = eval_linear_probe(F1, s1, F2, s2)["acc"]
            Fa, ya, sa = np.concatenate([F1, F2]), np.concatenate([y1, y2]), np.concatenate([s1, s2])
            ct = [eval_linear_probe(Fa[sa != sid], ya[sa != sid], Fa[sa == sid], ya[sa == sid])["acc"] for sid in np.unique(sa)]
            bres[aname] = {"id_within": float(id_w), "id_xsess": float(id_x), "task_cross": float(np.mean(ct))}
            log(f"ID {bname} {aname}: id_w={id_w:.3f} id_x={id_x:.3f} task_x={np.mean(ct):.3f}")
        summary[bname] = bres
    return summary


def run_luna_high_aug(root: Path, max_subj: int | None = None) -> dict:
    """Test our hypothesis: does random HPF strictly >= 1.0 Hz ([1.0, 1.5, 2.0, 2.5] Hz) cure LUNA FT?"""
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from braindecode.models import LUNA

    log("=== LUNA >= 1.0 Hz AUG FIX TEST (bci2a) ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_ds(root, "bci2a", max_subj)
    out = {}

    def make_p(x, y, p, seed):
        rng = np.random.default_rng(seed)
        x05, x10 = bandpass(x, 200.0, 0.5, 40.0), bandpass(x, 200.0, 1.0, 40.0)
        draw = rng.random(len(y))
        m = np.where(y == 1, draw < p, draw < (1.0 - p))
        o = x05.copy(); o[m] = x10[m]
        return o

    for p in (0.80, 1.00):
        for mode, cutoffs in [("ft_rand_1.0_2.5", [1.0, 1.5, 2.0, 2.5]), ("ft_fixed_1.5", [1.5])]:
            ss, sc, sr = [], [], []
            for s, ((X1, y1, _), (X2, y2, _)) in data.items():
                yb1 = np.isin(y1, [2, 3]).astype(np.int64)
                yb2 = np.isin(y2, [2, 3]).astype(np.int64)
                X1s = make_p(X1[:, :, :400], yb1, p, 1000 * s + int(p * 100))
                X2s = make_p(X2[:, :, :400], yb2, p, 2000 * s + int(p * 100))
                X2r = make_p(X2[:, :, :400], yb2, 1.0 - p, 2000 * s + int(p * 100))
                # Note: for fixed 1.5 Hz, test clean at 1.5 Hz as well to measure true harmonized accuracy!
                eval_fc = 1.5 if mode == "ft_fixed_1.5" else 0.5
                X2c = bandpass(X2[:, :, :400], 200.0, eval_fc, 40.0)

                torch.manual_seed(s)
                rng = np.random.default_rng(s)
                m = LUNA.from_pretrained(
                    "PulpBio/LUNA", filename="LUNA_base.safetensors",
                    n_outputs=2, n_chans=22, n_times=400, embed_dim=64, num_queries=4, depth=8,
                ).to(dev)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
                crit = nn.CrossEntropyLoss()
                pool = [torch.from_numpy(zscore_trial(bandpass(X1s, 200.0, fc, 40.0))).float() for fc in cutoffs]
                ytr = torch.from_numpy(yb1)
                n = len(ytr)
                for _ in range(12):
                    m.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 32):
                        idx = perm[i:i + 32]
                        picks = rng.integers(0, len(pool), size=len(idx))
                        b = torch.stack([pool[k][j] for k, j in zip(picks, idx.tolist())]).to(dev)
                        loss = crit(m(b), ytr[idx].to(dev))
                        opt.zero_grad(); loss.backward(); opt.step()

                def score(arr):
                    m.eval()
                    Xt = torch.from_numpy(zscore_trial(arr)).float()
                    pr = []
                    with torch.no_grad():
                        for i in range(0, len(Xt), 64):
                            pr.append(torch.softmax(m(Xt[i:i + 64].to(dev)), dim=-1)[:, 1].cpu().numpy())
                    return float(roc_auc_score(yb2, np.concatenate(pr)))

                # For fixed 1.5 Hz, also harmonize skewed tests at 1.5 Hz!
                if mode == "ft_fixed_1.5":
                    X2s_e = bandpass(X2s, 200.0, 1.5, 40.0)
                    X2r_e = bandpass(X2r, 200.0, 1.5, 40.0)
                else:
                    X2s_e, X2r_e = X2s, X2r
                ss.append(score(X2s_e)); sc.append(score(X2c)); sr.append(score(X2r_e))
                del m, opt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ms, mc, mr = bootstrap_ci(ss), bootstrap_ci(sc), bootstrap_ci(sr)
            out[f"p={p:.2f}|{mode}"] = {
                "same": ms[0], "same_ci95": ms[1:],
                "clean": mc[0], "clean_ci95": mc[1:],
                "rev": mr[0], "rev_ci95": mr[1:],
                "flip_gap": float(ms[0] - mr[0]),
            }
            log(f"LUNA_FIX p={p:.2f} {mode}: same={ms[0]:.3f} clean={mc[0]:.3f} rev={mr[0]:.3f} flip={ms[0]-mr[0]:+.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_s = 2 if args.smoke else None

    from wave2e_adapters import check_embed_health, try_load_wave2e
    adapters, alog = try_load_wave2e()
    log(f"Wave 2e Adapters: {alog}")

    res = {"smoke": args.smoke, "adapter_log": alog}
    # Run LUNA >= 1.0 Hz fix FIRST (fast ~4 min!)
    res["luna_high_aug"] = run_luna_high_aug(root, max_s)
    save_json(out / "wave2e_main_results.json", res)

    res["audit"] = run_audit_suite(root, adapters, check_embed_health, max_s)
    save_json(out / "wave2e_main_results.json", res)

    if adapters:
        res["curves"] = run_partial_curves(root, adapters, max_s)
        save_json(out / "wave2e_main_results.json", res)
        res["identity_bands"] = run_identity_bands(root, adapters, max_s)
        save_json(out / "wave2e_main_results.json", res)

    (out / "WAVE2E_MAIN_SUMMARY.md").write_text("# Wave 2e Main (REVE, EEGPT, BIOT, MIND-EEG, LUNA>=1Hz)\n\n```json\n" + json.dumps(res, indent=2)[:12000] + "\n```\n")
    log("WAVE2E_MAIN_DONE")


if __name__ == "__main__":
    main()
