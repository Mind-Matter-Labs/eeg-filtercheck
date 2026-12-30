"""Wave 2c: Partial HPF-skew curve (p=0.50..1.00) + reversed-skew flip (1-p) + random-HPF-aug fix test.

Directly answers:
  1. At what partial site/firmware imbalance (p=0.60, 0.70, 0.80, 0.90, 1.00) do all 4 EEG FMs break vs bp_lr/riemann?
  2. Does AUROC drop BELOW 0.50 on the reversed test set (1-p), proving the model predicts the filter instead of the brain?
  3. Does random HPF augmentation (0.3-1.5 Hz) during end-to-end CBraMod fine-tuning cure the hijack?
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import bandpass, eval_linear_probe, eval_riemann, log_bandpower_feats, shortcut_reliance_index


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_partial_hpf(x: np.ndarray, y: np.ndarray, fs: float, p: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute BOTH 0.5 Hz and 1.0 Hz versions per trial (fast!), then assign deterministically via prob p.

    Returns (X_skew, is_1hz_bool). For y==1, P(1.0 Hz) = p; for y==0, P(1.0 Hz) = 1 - p.
    """
    rng = np.random.default_rng(seed)
    x05 = bandpass(x, fs, 0.5, 40.0)
    x10 = bandpass(x, fs, 1.0, 40.0)
    draw = rng.random(len(y))
    use10 = np.where(y == 1, draw < p, draw < (1.0 - p))
    out = x05.copy()
    out[use10] = x10[use10]
    return out, use10


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], np.float64)
    if len(arr) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return [float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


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


def run_partial_curve(root: Path, adapters: dict, dname: str, crop_T: int, bin_fn, ps: list[float], max_subj: int | None = None) -> dict:
    """Super fast! Precomputes FM embeddings on X_05 and X_10 ONCE per subject, then slices per p!"""
    log(f"=== Partial-skew curve: {dname} (ps={ps}) ===")
    data = load_ds(root, dname, max_subj)
    bag: dict[tuple[str, float, str], list[float]] = {}

    for s, ((X1, y1, ch), (X2, y2, _)) in data.items():
        yb1, yb2 = bin_fn(y1), bin_fn(y2)
        X1c, X2c = X1[:, :, :crop_T], X2[:, :, :crop_T]
        # Exact mathematical equivalence: filter once, embed once, mix by boolean mask use10!
        X1_05, X1_10 = bandpass(X1c, 200.0, 0.5, 40.0), bandpass(X1c, 200.0, 1.0, 40.0)
        X2_05, X2_10 = bandpass(X2c, 200.0, 0.5, 40.0), bandpass(X2c, 200.0, 1.0, 40.0)

        feats = {}
        feats["bp_lr"] = (
            log_bandpower_feats(X1_05, 200.0), log_bandpower_feats(X1_10, 200.0),
            log_bandpower_feats(X2_05, 200.0), log_bandpower_feats(X2_10, 200.0),
        )
        for aname, ad in adapters.items():
            try:
                feats[aname] = (
                    ad.embed(X1_05, ch, fs=200.0), ad.embed(X1_10, ch, fs=200.0),
                    ad.embed(X2_05, ch, fs=200.0), ad.embed(X2_10, ch, fs=200.0),
                )
            except Exception as e:
                log(f"  {dname} {aname} s{s} fail: {e}")

        for p in ps:
            rng1, rng2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
            d1, d2 = rng1.random(len(yb1)), rng2.random(len(yb2))
            m1 = np.where(yb1 == 1, d1 < p, d1 < (1.0 - p))
            m2_same = np.where(yb2 == 1, d2 < p, d2 < (1.0 - p))
            m2_rev = np.where(yb2 == 1, d2 < (1.0 - p), d2 < p)

            # Compact Riemannian (mix waveforms)
            X1m = np.where(m1[:, None, None], X1_10, X1_05)
            X2s = np.where(m2_same[:, None, None], X2_10, X2_05)
            X2r = np.where(m2_rev[:, None, None], X2_10, X2_05)
            bag.setdefault(("riemann", p, "same"), []).append(eval_riemann(X1m[:, :, ::2], yb1, X2s[:, :, ::2], yb2).get("auroc", float("nan")))
            bag.setdefault(("riemann", p, "clean"), []).append(eval_riemann(X1m[:, :, ::2], yb1, X2_05[:, :, ::2], yb2).get("auroc", float("nan")))
            bag.setdefault(("riemann", p, "rev"), []).append(eval_riemann(X1m[:, :, ::2], yb1, X2r[:, :, ::2], yb2).get("auroc", float("nan")))

            for mdl, (F1_05, F1_10, F2_05, F2_10) in feats.items():
                F1m = np.where(m1[:, None], F1_10, F1_05)
                F2s = np.where(m2_same[:, None], F2_10, F2_05)
                F2r = np.where(m2_rev[:, None], F2_10, F2_05)
                a_same = eval_linear_probe(F1m, yb1, F2s, yb2)["auroc"]
                a_cl = eval_linear_probe(F1m, yb1, F2_05, yb2)["auroc"]
                a_rev = eval_linear_probe(F1m, yb1, F2r, yb2)["auroc"]
                bag.setdefault((mdl, p, "same"), []).append(a_same)
                bag.setdefault((mdl, p, "clean"), []).append(a_cl)
                bag.setdefault((mdl, p, "rev"), []).append(a_rev)
        log(f"  {dname} sub{s} done")

    summary = {}
    for mdl in sorted(set(k[0] for k in bag)):
        summary[mdl] = {}
        for p in ps:
            sm = bootstrap_ci(bag[(mdl, p, "same")])
            cl = bootstrap_ci(bag[(mdl, p, "clean")])
            rv = bootstrap_ci(bag[(mdl, p, "rev")])
            sris = [shortcut_reliance_index(a, b, 0.5) for a, b in zip(bag[(mdl, p, "same")], bag[(mdl, p, "clean")]) if np.isfinite(a) and np.isfinite(b)]
            summary[mdl][f"p={p:.2f}"] = {
                "same": sm[0], "same_ci95": sm[1:],
                "clean": cl[0], "clean_ci95": cl[1:],
                "rev": rv[0], "rev_ci95": rv[1:],
                "flip_gap_same_minus_rev": sm[0] - rv[0],
                "sri_mean": bootstrap_ci(sris)[0],
            }
        log(f"SUMMARY {dname} {mdl}: " + " | ".join(
            f"p={p:.1f} same={summary[mdl][f'p={p:.2f}']['same']:.3f} cl={summary[mdl][f'p={p:.2f}']['clean']:.3f} rev={summary[mdl][f'p={p:.2f}']['rev']:.3f}"
            for p in ps
        ))
    return summary


def run_hpf_aug_fix(root: Path, cb, max_subj: int | None = None) -> dict:
    """Test whether random HPF augmentation (0.3-1.5 Hz) during CBraMod fine-tuning cures the hijack at p=0.80 & p=1.00!"""
    if cb is None:
        return {"skipped": True}
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from wave2_adapters import _to_patches

    log("=== CBraMod Fine-Tune Fix Test: naive vs rand-HPF-aug (0.3-1.5 Hz) ===")
    data = load_ds(root, "bci2a", max_subj)
    out = {}

    for p in (0.80, 1.00):
        # Precompute 5 HPF variants per trial for fast on-the-fly random HPF aug
        aug_cutoffs = [0.3, 0.5, 0.8, 1.0, 1.5]
        for mode in ("ft_naive", "ft_rand_hpf"):
            s_same, s_cl, s_rev = [], [], []
            for s, ((X1, y1, _), (X2, y2, _)) in data.items():
                yb1 = np.isin(y1, [2, 3]).astype(np.int64)
                yb2 = np.isin(y2, [2, 3]).astype(np.int64)
                X1c, X2c = X1[:, :, :400], X2[:, :, :400]
                X1s, m1 = make_partial_hpf(X1c, yb1, 200.0, p, seed=1000 * s + int(p * 100))
                X2s, _ = make_partial_hpf(X2c, yb2, 200.0, p, seed=2000 * s + int(p * 100))
                X2r, _ = make_partial_hpf(X2c, yb2, 200.0, 1.0 - p, seed=2000 * s + int(p * 100))
                X2_cl = bandpass(X2c, 200.0, 0.5, 40.0)

                torch.manual_seed(s)
                rng = np.random.default_rng(s)
                m = cb.CBraMod().to(cb.dev)
                m.load_state_dict(torch.load(cb.weights_path, map_location=cb.dev))
                m.proj_out = nn.Identity()
                head = nn.Linear(400, 2).to(cb.dev)
                opt = torch.optim.AdamW([{"params": m.parameters(), "lr": 1e-4}, {"params": head.parameters(), "lr": 5e-4}], weight_decay=1e-2)
                crit = nn.CrossEntropyLoss()

                if mode == "ft_rand_hpf":
                    # Randomize HPF cutoff on top of skewed X1s across 5 cutoffs (breaks filter-label correlation!)
                    pool = [torch.from_numpy(_to_patches(bandpass(X1s, 200.0, fc, 40.0) / 100.0, 200)).float() for fc in aug_cutoffs]
                else:
                    pool = [torch.from_numpy(_to_patches(X1s / 100.0, 200)).float()]
                ytr = torch.from_numpy(yb1)
                n = len(ytr)
                for _ in range(12):
                    m.train(); head.train()
                    perm = torch.randperm(n)
                    for i in range(0, n, 32):
                        idx = perm[i:i + 32]
                        if mode == "ft_rand_hpf":
                            picks = rng.integers(0, len(pool), size=len(idx))
                            b = torch.stack([pool[k][j] for k, j in zip(picks, idx.tolist())]).to(cb.dev)
                        else:
                            b = pool[0][idx].to(cb.dev)
                        h = m(b).mean(2)
                        emb = torch.cat([h.mean(1), h.std(1)], dim=-1)
                        loss = crit(head(emb), ytr[idx].to(cb.dev))
                        opt.zero_grad(); loss.backward(); opt.step()

                def score(arr):
                    m.eval(); head.eval()
                    Xt = torch.from_numpy(_to_patches(arr / 100.0, 200)).float()
                    probs = []
                    with torch.no_grad():
                        for i in range(0, len(Xt), 64):
                            b = Xt[i:i + 64].to(cb.dev)
                            h = m(b).mean(2)
                            emb = torch.cat([h.mean(1), h.std(1)], dim=-1)
                            probs.append(torch.softmax(head(emb), dim=-1)[:, 1].cpu().numpy())
                    return float(roc_auc_score(yb2, np.concatenate(probs)))

                s_same.append(score(X2s)); s_cl.append(score(X2_cl)); s_rev.append(score(X2r))
                del m, head, opt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            out[f"p={p:.2f}|{mode}"] = {
                "same": bootstrap_ci(s_same)[0], "same_ci95": bootstrap_ci(s_same)[1:],
                "clean": bootstrap_ci(s_cl)[0], "clean_ci95": bootstrap_ci(s_cl)[1:],
                "rev": bootstrap_ci(s_rev)[0], "rev_ci95": bootstrap_ci(s_rev)[1:],
                "flip_gap": float(np.mean(s_same) - np.mean(s_rev)),
            }
            log(f"FIX p={p:.2f} {mode}: same={np.mean(s_same):.3f} clean={np.mean(s_cl):.3f} rev={np.mean(s_rev):.3f} flip={np.mean(s_same)-np.mean(s_rev):+.3f}")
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
    ps = [0.50, 0.70, 1.00] if args.smoke else [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    max_s = 2 if args.smoke else None

    from wave2_adapters import try_load_wave2
    adapters, _, alog = try_load_wave2(args.cbramod_repo, args.cbramod_weights, enable_zuna=False)
    log(f"Wave 2c Adapters: {alog}")

    res = {"smoke": args.smoke, "adapter_log": alog, "curves": {}}
    res["curves"]["bci2a"] = run_partial_curve(root, adapters, "bci2a", 400, lambda y: np.isin(y, [2, 3]).astype(np.int64), ps, max_s)
    (out / "wave2c_results.json").write_text(json.dumps(res, indent=2))
    res["curves"]["bci2b"] = run_partial_curve(root, adapters, "bci2b", 400, lambda y: y.astype(np.int64), ps, max_s)
    (out / "wave2c_results.json").write_text(json.dumps(res, indent=2))
    res["hpf_aug_fix"] = run_hpf_aug_fix(root, adapters.get("cbramod"), max_s)
    (out / "wave2c_results.json").write_text(json.dumps(res, indent=2))
    (out / "WAVE2C_SUMMARY.md").write_text("# Wave 2c Partial-Skew & HPF-Aug Fix\n\n```json\n" + json.dumps(res, indent=2)[:12000] + "\n```\n")
    log("WAVE2C_DONE")


if __name__ == "__main__":
    main()
