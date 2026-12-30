"""Wave 2h (Py 3.11 venv): Generalization to Sleep-EDF (n=20, cross-night slow-wave sleep!)
+ PhysioNet EEGMMIDB (n=30, 64-ch!) across 7 EEG FMs + 2 classical baselines + Sleep-EDF FT test.

Tests the exact 2 biggest reviewer objections:
  1. Small n=6-9 -> n=20 (Sleep-EDF) + n=30 (EEGMMIDB) = 74 total subjects across 5 datasets!
  2. BCI-only (MI/ErrP) -> real clinical Sleep Staging where 0.5-4 Hz delta IS the true brain signal!
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, eval_cv_probe, eval_linear_probe, eval_riemann, log_bandpower_feats, notch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def causal_bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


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
    raise ValueError(kind)


def run_audit(root: Path, adapters: dict, dname: str, check_health, max_subj: int | None = None) -> dict:
    log(f"=== AUDIT {dname} ===")
    data = load_ds(root, dname, max_subj)
    if not data:
        return {"skipped": True, "reason": "no subjects"}
    skews = ["clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase"]
    s0 = sorted(data.keys())[0]
    (X0, _, ch0), _ = data[s0]
    healthy, health = {}, {}
    for aname, ad in adapters.items():
        try:
            E0 = ad.embed(bandpass(X0[:8], 200.0, 0.5, 40.0), ch0, fs=200.0)
            hs = check_health(f"{aname}|{dname}", E0)
            health[aname] = hs
            if hs["nan_frac"] > 0.05 or hs["mean_std_across_samples"] < 1e-6:
                log(f"SKIP {aname}|{dname}: degenerate {hs}")
                continue
            healthy[aname] = ad
            log(f"HEALTH {aname}|{dname}: dim={hs['dim']} std={hs['mean_std_across_samples']:.4f}")
        except Exception as e:
            health[aname] = {"error": str(e)}
            log(f"SKIP {aname}|{dname}: {e}")

    bag: dict[tuple[str, str, str], list[float]] = {}
    for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data.items()):
        for sk in skews:
            A1, _ = inject_pair(X1, y1, sk)
            A2s, A2c = inject_pair(X2, y2, sk)
            # Classical baselines
            bag.setdefault(("bp_lr", sk, "skew"), []).append(
                eval_linear_probe(log_bandpower_feats(A1, 200.0), y1, log_bandpower_feats(A2s, 200.0), y2)["auroc"]
            )
            bag.setdefault(("bp_lr", sk, "clean"), []).append(
                eval_linear_probe(log_bandpower_feats(A1, 200.0), y1, log_bandpower_feats(A2c, 200.0), y2)["auroc"]
            )
            if X1.shape[1] <= 32:  # fast covariance for 2-ch sleepedf (skip 64-ch slowness if needed)
                bag.setdefault(("riemann", sk, "skew"), []).append(eval_riemann(A1[:, :, ::2], y1, A2s[:, :, ::2], y2).get("auroc", float("nan")))
                bag.setdefault(("riemann", sk, "clean"), []).append(eval_riemann(A1[:, :, ::2], y1, A2c[:, :, ::2], y2).get("auroc", float("nan")))
            else:
                bag.setdefault(("riemann", sk, "skew"), []).append(eval_riemann(A1[:, :, ::4], y1, A2s[:, :, ::4], y2).get("auroc", float("nan")))
                bag.setdefault(("riemann", sk, "clean"), []).append(eval_riemann(A1[:, :, ::4], y1, A2c[:, :, ::4], y2).get("auroc", float("nan")))
            for aname, ad in healthy.items():
                try:
                    E1 = ad.embed(A1, ch, fs=200.0)
                    E2s = ad.embed(A2s, ch, fs=200.0)
                    E2c = ad.embed(A2c, ch, fs=200.0)
                    bag.setdefault((aname, sk, "skew"), []).append(eval_linear_probe(E1, y1, E2s, y2)["auroc"])
                    bag.setdefault((aname, sk, "clean"), []).append(eval_linear_probe(E1, y1, E2c, y2)["auroc"])
                except Exception as e:
                    log(f"  fail {aname} {dname} {sk} s{s}: {e}")
        log(f"  {dname} sub{s:02d} done")

    summary = {}
    for mdl in sorted(set(k[0] for k in bag)):
        summary[mdl] = {}
        for sk in skews:
            sm = bootstrap_ci(bag[(mdl, sk, "skew")])
            cl = bootstrap_ci(bag[(mdl, sk, "clean")])
            summary[mdl][sk] = {
                "auroc_skew": sm[0], "skew_ci95": sm[1:],
                "auroc_eval_clean": cl[0], "clean_ci95": cl[1:],
                "delta": sm[0] - cl[0], "agg_sri": agg_sri(sm[0], cl[0]),
            }
        log(f"SUMMARY {dname} {mdl:10s}: " + " | ".join(
            f"{sk}={summary[mdl][sk]['auroc_skew']:.3f}->{summary[mdl][sk]['auroc_eval_clean']:.3f}"
            for sk in skews
        ))
    return {"n_subj": len(data), "health": health, "summary": summary}


def run_sleepedf_curve(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    log("=== SLEEP-EDF PARTIAL-SKEW CURVE ===")
    data = load_ds(root, "sleepedf", max_subj)
    ps = [0.50, 0.70, 0.80, 0.90, 1.00]
    bag: dict[tuple[str, float, str], list[float]] = {}
    for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data.items()):
        X1_05, X1_10 = bandpass(X1, 200.0, 0.5, 40.0), bandpass(X1, 200.0, 1.0, 40.0)
        X2_05, X2_10 = bandpass(X2, 200.0, 0.5, 40.0), bandpass(X2, 200.0, 1.0, 40.0)
        feats = {"bp_lr": (log_bandpower_feats(X1_05, 200.0), log_bandpower_feats(X1_10, 200.0), log_bandpower_feats(X2_05, 200.0), log_bandpower_feats(X2_10, 200.0))}
        for aname, ad in adapters.items():
            try:
                feats[aname] = (ad.embed(X1_05, ch, fs=200.0), ad.embed(X1_10, ch, fs=200.0), ad.embed(X2_05, ch, fs=200.0), ad.embed(X2_10, ch, fs=200.0))
            except Exception as e:
                log(f"  sleep curve skip {aname} s{s}: {e}")
        for p in ps:
            r1, r2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
            d1, d2 = r1.random(len(y1)), r2.random(len(y2))
            m1 = np.where(y1 == 1, d1 < p, d1 < (1.0 - p))
            m2s = np.where(y2 == 1, d2 < p, d2 < (1.0 - p))
            m2r = np.where(y2 == 1, d2 < (1.0 - p), d2 < p)
            for mdl, (F1_05, F1_10, F2_05, F2_10) in feats.items():
                F1m = np.where(m1[:, None], F1_10, F1_05)
                F2s = np.where(m2s[:, None], F2_10, F2_05)
                F2r = np.where(m2r[:, None], F2_10, F2_05)
                bag.setdefault((mdl, p, "same"), []).append(eval_linear_probe(F1m, y1, F2s, y2)["auroc"])
                bag.setdefault((mdl, p, "clean"), []).append(eval_linear_probe(F1m, y1, F2_05, y2)["auroc"])
                bag.setdefault((mdl, p, "rev"), []).append(eval_linear_probe(F1m, y1, F2r, y2)["auroc"])
        log(f"  sleepedf curve sub{s:02d} done")
    out = {}
    for mdl in sorted(set(k[0] for k in bag)):
        out[mdl] = {}
        for p in ps:
            sm, cl, rv = bootstrap_ci(bag[(mdl, p, "same")]), bootstrap_ci(bag[(mdl, p, "clean")]), bootstrap_ci(bag[(mdl, p, "rev")])
            out[mdl][f"p={p:.2f}"] = {"same": sm[0], "same_ci95": sm[1:], "clean": cl[0], "clean_ci95": cl[1:], "rev": rv[0], "rev_ci95": rv[1:], "flip_gap": sm[0] - rv[0]}
        log(f"SLEEP CURVE {mdl:10s}: " + " | ".join(f"p={p:.1f} {out[mdl][f'p={p:.2f}']['same']:.3f}/{out[mdl][f'p={p:.2f}']['rev']:.3f}" for p in ps))
    return out


def run_sleepedf_ft_fix(root: Path, cb, max_subj: int | None = None) -> dict:
    """Critical scientific test: on Sleep-EDF (where 0.5-4 Hz delta IS real signal!),
    does random HPF aug cure the shortcut WITHOUT hurting real sleep staging?"""
    if cb is None:
        return {"skipped": True}
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from wave2_adapters import _to_patches

    log("=== SLEEP-EDF CBraMod FT FIX TEST (delta-wave task!) ===")
    data = load_ds(root, "sleepedf", max_subj)
    out = {}

    def make_p(x, y, p, seed):
        rng = np.random.default_rng(seed)
        x05, x10 = bandpass(x, 200.0, 0.5, 40.0), bandpass(x, 200.0, 1.0, 40.0)
        d = rng.random(len(y))
        m = np.where(y == 1, d < p, d < (1.0 - p))
        o = x05.copy(); o[m] = x10[m]
        return o

    for p in (0.80, 1.00):
        for mode, cutoffs in [
            ("ft_naive", None),
            ("ft_rand_0.3_1.5", [0.3, 0.5, 0.8, 1.0, 1.5]),
            ("ft_rand_1.0_2.5", [1.0, 1.5, 2.0, 2.5]),
        ]:
            ss, sc, sr = [], [], []
            for s, ((X1, y1, _), (X2, y2, _)) in sorted(data.items()):
                X1s = make_p(X1, y1, p, 1000 * s + int(p * 100))
                X2s = make_p(X2, y2, p, 2000 * s + int(p * 100))
                X2r = make_p(X2, y2, 1.0 - p, 2000 * s + int(p * 100))
                X2c = bandpass(X2, 200.0, 0.5, 40.0)

                torch.manual_seed(s)
                rng = np.random.default_rng(s)
                m = cb.CBraMod().to(cb.dev)
                m.load_state_dict(torch.load(cb.weights_path, map_location=cb.dev))
                m.proj_out = nn.Identity()
                head = nn.Linear(400, 2).to(cb.dev)
                opt = torch.optim.AdamW([{"params": m.parameters(), "lr": 1e-4}, {"params": head.parameters(), "lr": 5e-4}], weight_decay=1e-2)
                crit = nn.CrossEntropyLoss()
                if cutoffs is None:
                    pool = [torch.from_numpy(_to_patches(X1s / 100.0, 200)).float()]
                else:
                    pool = [torch.from_numpy(_to_patches(bandpass(X1s, 200.0, fc, 40.0) / 100.0, 200)).float() for fc in cutoffs]
                ytr = torch.from_numpy(y1.astype(np.int64))
                n = len(ytr)
                for _ in range(10):
                    m.train(); head.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 32):
                        idx = perm[i:i + 32]
                        if len(pool) == 1:
                            b = pool[0][idx].to(cb.dev)
                        else:
                            picks = rng.integers(0, len(pool), size=len(idx))
                            b = torch.stack([pool[k][j] for k, j in zip(picks, idx.tolist())]).to(cb.dev)
                        h = m(b).mean(2)
                        emb = torch.cat([h.mean(1), h.std(1)], dim=-1)
                        loss = crit(head(emb), ytr[idx].to(cb.dev))
                        opt.zero_grad(); loss.backward(); opt.step()

                def score(arr):
                    m.eval(); head.eval()
                    Xt = torch.from_numpy(_to_patches(arr / 100.0, 200)).float()
                    pr = []
                    with torch.no_grad():
                        for i in range(0, len(Xt), 64):
                            h = m(Xt[i:i + 64].to(cb.dev)).mean(2)
                            emb = torch.cat([h.mean(1), h.std(1)], dim=-1)
                            pr.append(torch.softmax(head(emb), dim=-1)[:, 1].cpu().numpy())
                    return float(roc_auc_score(y2, np.concatenate(pr)))

                ss.append(score(X2s)); sc.append(score(X2c)); sr.append(score(X2r))
                del m, head, opt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ms, mc, mr = bootstrap_ci(ss), bootstrap_ci(sc), bootstrap_ci(sr)
            out[f"p={p:.2f}|{mode}"] = {"same": ms[0], "same_ci95": ms[1:], "clean": mc[0], "clean_ci95": mc[1:], "rev": mr[0], "rev_ci95": mr[1:], "flip_gap": float(ms[0] - mr[0])}
            log(f"SLEEP_FIX p={p:.2f} {mode:16s}: same={ms[0]:.3f} clean={mc[0]:.3f} rev={mr[0]:.3f} flip={ms[0]-mr[0]:+.3f}")
    return out


def run_mmidb_identity(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    """30-subject identity vs task check (kills n=9 limitation!)."""
    log("=== EEGMMIDB 30-SUBJ IDENTITY VS TASK ===")
    data = load_ds(root, "eegmmidb", max_subj)
    if len(data) < 5:
        return {"skipped": True}
    bag: dict[str, dict[str, list]] = {}
    for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data.items()):
        X1f, X2f = bandpass(X1, 200.0, 0.5, 40.0), bandpass(X2, 200.0, 0.5, 40.0)
        d0 = bag.setdefault("bp_lr", {"F1": [], "y1": [], "s1": [], "F2": [], "y2": [], "s2": []})
        d0["F1"].append(log_bandpower_feats(X1f, 200.0)); d0["y1"].append(y1); d0["s1"].append(np.full(len(y1), s))
        d0["F2"].append(log_bandpower_feats(X2f, 200.0)); d0["y2"].append(y2); d0["s2"].append(np.full(len(y2), s))
        for aname, ad in adapters.items():
            try:
                E1, E2 = ad.embed(X1f, ch, fs=200.0), ad.embed(X2f, ch, fs=200.0)
                dm = bag.setdefault(aname, {"F1": [], "y1": [], "s1": [], "F2": [], "y2": [], "s2": []})
                dm["F1"].append(E1); dm["y1"].append(y1); dm["s1"].append(np.full(len(y1), s))
                dm["F2"].append(E2); dm["y2"].append(y2); dm["s2"].append(np.full(len(y2), s))
            except Exception as e:
                log(f"  mmidb id skip {aname} s{s}: {e}")
    out = {}
    for mdl, d in bag.items():
        F1, y1, s1 = np.concatenate(d["F1"]), np.concatenate(d["y1"]), np.concatenate(d["s1"])
        F2, y2, s2 = np.concatenate(d["F2"]), np.concatenate(d["y2"]), np.concatenate(d["s2"])
        id_w = eval_cv_probe(F1, s1, n_splits=5)["acc"]
        id_x = eval_linear_probe(F1, s1, F2, s2)["acc"]
        out[mdl] = {"id_within": float(id_w), "id_xsess": float(id_x), "n_subj": int(len(np.unique(s1)))}
        log(f"MMIDB_ID {mdl:10s} (n={len(np.unique(s1))}): id_w={id_w:.3f} id_x={id_x:.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--cbramod_repo", default=None)
    ap.add_argument("--cbramod_weights", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_s = 3 if args.smoke else None

    from wave2_adapters import check_embed_health, try_load_wave2
    from wave2e_adapters import BraindecodeBIOTAdapter, BraindecodeEEGPTAdapter, MINDEEGAdapter

    adapters, _, alog = try_load_wave2(args.cbramod_repo, args.cbramod_weights, enable_zuna=False)
    for key, cls in [("mind_eeg", MINDEEGAdapter), ("eegpt", BraindecodeEEGPTAdapter), ("biot", BraindecodeBIOTAdapter)]:
        try:
            adapters[key] = cls()
            alog[key] = "OK"
        except Exception as e:
            alog[key] = f"FAIL: {e}"
            traceback.print_exc()
    log(f"Wave 2h Adapters: {alog}")

    res = {"adapter_log": alog, "smoke": args.smoke}
    res["sleepedf_audit"] = run_audit(root, adapters, "sleepedf", check_embed_health, max_s)
    save_json(out / "wave2h_main_results.json", res)

    res["sleepedf_curve"] = run_sleepedf_curve(root, adapters, max_s)
    save_json(out / "wave2h_main_results.json", res)

    res["sleepedf_ft_fix"] = run_sleepedf_ft_fix(root, adapters.get("cbramod"), max_s)
    save_json(out / "wave2h_main_results.json", res)

    res["eegmmidb_audit"] = run_audit(root, adapters, "eegmmidb", check_embed_health, max_s)
    save_json(out / "wave2h_main_results.json", res)

    res["eegmmidb_identity"] = run_mmidb_identity(root, adapters, max_s)
    save_json(out / "wave2h_main_results.json", res)

    (out / "WAVE2H_MAIN_SUMMARY.md").write_text("# Wave 2h Main (Sleep-EDF n=20 + EEGMMIDB n=30)\n\n```json\n" + json.dumps(res, indent=2)[:12000] + "\n```\n")
    log("WAVE2H_MAIN_DONE")


if __name__ == "__main__":
    main()
