"""Wave 2d: Reviewer-proofing controls + cross-architecture FT random-HPF fix.

1. In-band controls (BCI IV 2a, n=9, all 4 FMs + bp_lr + riemann):
   - notch_20: 20 Hz Q=30 notch inside the 0.5-40 Hz passband (proves narrow-band in-band notch doesn't hijack)
   - hpf_on_mubeta: data pre-restricted to 8-30 Hz, then 0.5 vs 1.0 Hz HPF applied (proves failure is specifically sub-Hz energy, NOT filter-order ringing!)
   - causal_vs_zerophase: same 0.5-40 Hz passband, causal sosfilt vs zero-phase sosfiltfilt (checks phase-response sensitivity!)
2. Cross-architecture end-to-end fine-tuning fix (p=0.80 & p=1.00, naive FT vs rand-HPF aug 0.3-1.5 Hz):
   - LaBraM (BCI IV 2a, 22-ch, n=9)
   - LUNA (BCI IV 2a, 22-ch, n=9)
   - CBraMod (BCI IV 2b, 3-ch wearable-like, n=9)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, eval_linear_probe, eval_riemann, log_bandpower_feats, notch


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


def make_partial_hpf(x: np.ndarray, y: np.ndarray, fs: float, p: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x05 = bandpass(x, fs, 0.5, 40.0)
    x10 = bandpass(x, fs, 1.0, 40.0)
    draw = rng.random(len(y))
    use10 = np.where(y == 1, draw < p, draw < (1.0 - p))
    out = x05.copy()
    out[use10] = x10[use10]
    return out


def run_inband_controls(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    log("=== W2d.1: In-Band Controls (BCI IV 2a) ===")
    data = load_ds(root, "bci2a", max_subj)
    ctrl_defs = ["clean", "notch_20", "hpf_on_mubeta", "causal_vs_zerophase"]
    bag: dict[tuple[str, str, str], list[float]] = {}

    def apply_ctrl(x: np.ndarray, y: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
        m = (y == 1)
        if kind == "clean":
            return bandpass(x, 200.0, 0.5, 40.0), bandpass(x, 200.0, 0.5, 40.0)
        if kind == "notch_20":
            c = bandpass(x, 200.0, 0.5, 40.0)
            s = c.copy()
            s[m] = notch(s[m], 200.0, 20.0, q=30.0)
            return s, c
        if kind == "hpf_on_mubeta":
            c = bandpass(x, 200.0, 8.0, 30.0)
            s = c.copy()
            s[m] = bandpass(s[m], 200.0, 1.0, 40.0)
            return s, c
        if kind == "causal_vs_zerophase":
            c = bandpass(x, 200.0, 0.5, 40.0)
            s = c.copy()
            s[m] = causal_bandpass(x[m], 200.0, 0.5, 40.0)
            return s, c
        raise ValueError(kind)

    for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
        yb1 = np.isin(y1, [2, 3]).astype(np.int64)
        yb2 = np.isin(y2, [2, 3]).astype(np.int64)
        X1c, X2c = X1[:, :, :400], X2[:, :, :400]
        for ck in ctrl_defs:
            A1, _ = apply_ctrl(X1c, yb1, ck)
            A2_sk, A2_cl = apply_ctrl(X2c, yb2, ck)
            bag.setdefault(("bp_lr", ck, "skew"), []).append(
                eval_linear_probe(log_bandpower_feats(A1, 200.0), yb1, log_bandpower_feats(A2_sk, 200.0), yb2)["auroc"]
            )
            bag.setdefault(("bp_lr", ck, "clean"), []).append(
                eval_linear_probe(log_bandpower_feats(A1, 200.0), yb1, log_bandpower_feats(A2_cl, 200.0), yb2)["auroc"]
            )
            bag.setdefault(("riemann", ck, "skew"), []).append(
                eval_riemann(A1[:, :, ::2], yb1, A2_sk[:, :, ::2], yb2).get("auroc", float("nan"))
            )
            bag.setdefault(("riemann", ck, "clean"), []).append(
                eval_riemann(A1[:, :, ::2], yb1, A2_cl[:, :, ::2], yb2).get("auroc", float("nan"))
            )
            for aname, ad in adapters.items():
                try:
                    E1 = ad.embed(A1, ch, fs=200.0)
                    E2s = ad.embed(A2_sk, ch, fs=200.0)
                    E2c = ad.embed(A2_cl, ch, fs=200.0)
                    bag.setdefault((aname, ck, "skew"), []).append(eval_linear_probe(E1, yb1, E2s, yb2)["auroc"])
                    bag.setdefault((aname, ck, "clean"), []).append(eval_linear_probe(E1, yb1, E2c, yb2)["auroc"])
                except Exception as e:
                    log(f"  ctrl {ck} {aname} s{s} fail: {e}")
        log(f"  ctrl sub{s} done")

    summary = {}
    for mdl in sorted(set(k[0] for k in bag)):
        summary[mdl] = {}
        for ck in ctrl_defs:
            sm = bootstrap_ci(bag[(mdl, ck, "skew")])
            cl = bootstrap_ci(bag[(mdl, ck, "clean")])
            summary[mdl][ck] = {
                "skew": sm[0], "skew_ci95": sm[1:],
                "clean": cl[0], "clean_ci95": cl[1:],
                "delta": sm[0] - cl[0],
                "agg_sri": agg_sri(sm[0], cl[0]),
            }
        log(f"CTRL {mdl:10s} | " + " | ".join(
            f"{ck}={summary[mdl][ck]['skew']:.3f}->{summary[mdl][ck]['clean']:.3f} (d={summary[mdl][ck]['delta']:+.3f})"
            for ck in ctrl_defs
        ))
    return summary


def _ft_single_model(model_kind: str, ad, X1s: np.ndarray, yb1: np.ndarray, X2s: np.ndarray, X2_cl: np.ndarray, X2r: np.ndarray, yb2: np.ndarray, ch: list[str], mode: str, seed: int) -> tuple[float, float, float]:
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from wave2_adapters import _to_patches, _zscore_per_ch_trial

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    aug_cutoffs = [0.3, 0.5, 0.8, 1.0, 1.5]
    dev = ad.dev

    if model_kind == "cbramod":
        m = ad.CBraMod().to(dev)
        m.load_state_dict(torch.load(ad.weights_path, map_location=dev))
        m.proj_out = nn.Identity()
        head = nn.Linear(400, 2).to(dev)
        opt = torch.optim.AdamW([{"params": m.parameters(), "lr": 1e-4}, {"params": head.parameters(), "lr": 5e-4}], weight_decay=1e-2)
        prep = lambda arr: torch.from_numpy(_to_patches(arr.astype(np.float32) / 100.0, 200)).float()
        def fwd_cb(b):
            h = m(b).mean(2)
            emb = torch.cat([h.mean(1), h.std(1)], dim=-1) if h.shape[1] > 1 else torch.cat([h[:, 0], torch.zeros_like(h[:, 0])], dim=-1)
            return head(emb)
        fwd = fwd_cb
        mods = (m, head)
    elif model_kind == "labram":
        n_pad = int(np.ceil(X1s.shape[-1] / 200.0) * 200)
        m = ad._build(X1s.shape[1], n_pad, ch).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
        prep = lambda arr: torch.from_numpy(arr.astype(np.float32) / 100.0).float()
        def fwd_lab(b):
            try:
                return m(b, ch_names=ch)
            except TypeError:
                return m(b)
        fwd = fwd_lab
        mods = (m,)
    elif model_kind == "luna":
        n_pad = int(np.ceil(X1s.shape[-1] / 40.0) * 40)
        m = ad.LUNA.from_pretrained(
            "PulpBio/LUNA", filename="LUNA_base.safetensors",
            n_outputs=2, n_chans=X1s.shape[1], n_times=n_pad, embed_dim=64, num_queries=4, depth=8,
        ).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-2)
        prep = lambda arr: torch.from_numpy(_zscore_per_ch_trial(arr)).float()
        fwd = lambda b: m(b)
        mods = (m,)
    else:
        raise ValueError(model_kind)

    crit = nn.CrossEntropyLoss()
    if mode == "ft_rand_hpf":
        pool = [prep(bandpass(X1s, 200.0, fc, 40.0)) for fc in aug_cutoffs]
    else:
        pool = [prep(X1s)]

    ytr = torch.from_numpy(yb1)
    n = len(ytr)
    for _ in range(12):
        for md in mods:
            md.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            if mode == "ft_rand_hpf":
                picks = rng.integers(0, len(pool), size=len(idx))
                b = torch.stack([pool[k][j] for k, j in zip(picks, idx.tolist())]).to(dev)
            else:
                b = pool[0][idx].to(dev)
            logits = fwd(b)
            loss = crit(logits, ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()

    def score(arr):
        for md in mods:
            md.eval()
        Xt = prep(arr)
        probs = []
        with torch.no_grad():
            for i in range(0, len(Xt), 64):
                lg = fwd(Xt[i:i + 64].to(dev))
                probs.append(torch.softmax(lg, dim=-1)[:, 1].cpu().numpy())
        return float(roc_auc_score(yb2, np.concatenate(probs)))

    res = (score(X2s), score(X2_cl), score(X2r))
    for md in mods:
        del md
    del opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_ft_fix_suite(root: Path, adapters: dict, max_subj: int | None = None) -> dict:
    log("=== W2d.2: Cross-Architecture FT Random-HPF Fix Suite ===")
    jobs = [
        ("labram|bci2a", "LaBraM FT (BCI IV 2a, 22-ch)", "labram", "bci2a", lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("luna|bci2a", "LUNA FT (BCI IV 2a, 22-ch)", "luna", "bci2a", lambda y: np.isin(y, [2, 3]).astype(np.int64)),
        ("cbramod|bci2b", "CBraMod FT (BCI IV 2b, 3-ch)", "cbramod", "bci2b", lambda y: y.astype(np.int64)),
    ]
    out = {}
    for key, title, mkind, dname, bin_fn in jobs:
        ad = adapters.get(mkind)
        if ad is None:
            out[key] = {"skipped": True, "reason": f"{mkind} adapter unavailable"}
            continue
        data = load_ds(root, dname, max_subj)
        res = {}
        ok = True
        for p in (0.80, 1.00):
            for mode in ("ft_naive", "ft_rand_hpf"):
                s_same, s_cl, s_rev = [], [], []
                for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
                    yb1, yb2 = bin_fn(y1), bin_fn(y2)
                    X1c, X2c = X1[:, :, :400], X2[:, :, :400]
                    X1s = make_partial_hpf(X1c, yb1, 200.0, p, seed=1000 * s + int(p * 100))
                    X2s = make_partial_hpf(X2c, yb2, 200.0, p, seed=2000 * s + int(p * 100))
                    X2r = make_partial_hpf(X2c, yb2, 200.0, 1.0 - p, seed=2000 * s + int(p * 100))
                    X2_cl = bandpass(X2c, 200.0, 0.5, 40.0)
                    try:
                        a, b, c = _ft_single_model(mkind, ad, X1s, yb1, X2s, X2_cl, X2r, yb2, ch, mode, seed=s)
                        s_same.append(a); s_cl.append(b); s_rev.append(c)
                    except Exception as e:
                        log(f"  FT_FAIL {key} p={p:.2f} {mode} s{s}: {e}")
                        ok = False
                        break
                if not s_same:
                    res[f"p={p:.2f}|{mode}"] = {"failed": True}
                    continue
                ms, mc, mr = bootstrap_ci(s_same), bootstrap_ci(s_cl), bootstrap_ci(s_rev)
                res[f"p={p:.2f}|{mode}"] = {
                    "same": ms[0], "same_ci95": ms[1:],
                    "clean": mc[0], "clean_ci95": mc[1:],
                    "rev": mr[0], "rev_ci95": mr[1:],
                    "flip_gap": float(ms[0] - mr[0]),
                }
                log(f"FIX {key} p={p:.2f} {mode}: same={ms[0]:.3f} clean={mc[0]:.3f} rev={mr[0]:.3f} flip={ms[0]-mr[0]:+.3f}")
        out[key] = {"title": title, "skipped": not ok and not any("same" in v for v in res.values()), "results": res}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cbramod_repo", default=None)
    ap.add_argument("--cbramod_weights", default=None)
    args = ap.parse_args()

    root, out = Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_s = 2 if args.smoke else None

    from wave2_adapters import try_load_wave2
    adapters, _, alog = try_load_wave2(args.cbramod_repo, args.cbramod_weights, enable_zuna=False)
    log(f"Wave 2d Adapters: {alog}")

    res = {"smoke": args.smoke, "adapter_log": alog}
    res["inband_controls"] = run_inband_controls(root, adapters, max_s)
    save_json(out / "wave2d_results.json", res)

    res["ft_fix"] = run_ft_fix_suite(root, adapters, max_s)
    save_json(out / "wave2d_results.json", res)
    (out / "WAVE2D_SUMMARY.md").write_text("# Wave 2d Controls & Cross-Arch FT Fix\n\n```json\n" + json.dumps(res, indent=2)[:12000] + "\n```\n")
    log("WAVE2D_DONE")


if __name__ == "__main__":
    main()
