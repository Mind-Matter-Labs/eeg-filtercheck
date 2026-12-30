"""Wave 2h (Py 3.12 isolated venv): Meta UBM (113k hrs) on Sleep-EDF (n=20) + EEGMMIDB (n=30)!"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import run_wave2e_ubm as u
from common import bandpass, eval_cv_probe, eval_linear_probe


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ubm = u.MetaUBMAdapter("base")
    u.log("Meta UBM (base) LOADED OK for Wave 2h!")
    res: dict = {"tag": "base", "datasets": {}, "sleepedf_curve": {}, "eegmmidb_identity": {}}
    skews = ["clean", "hpf_0.5_vs_1.0", "hpf_0.5_vs_0.8", "lpf_40_vs_35", "scale_1.08", "notch_20", "causal_vs_zerophase"]

    for dname in ("sleepedf", "eegmmidb"):
        u.log(f"=== UBM {dname} ===")
        data = u.load_ds(root, dname)
        if not data:
            continue
        bag: dict[tuple[str, str], list[float]] = {}
        for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data.items()):
            for sk in skews:
                A1, _ = u.inject_pair(X1, y1, sk)
                A2s, A2c = u.inject_pair(X2, y2, sk)
                E1, E2s, E2c = ubm.embed(A1, ch, fs=200.0), ubm.embed(A2s, ch, fs=200.0), ubm.embed(A2c, ch, fs=200.0)
                bag.setdefault((sk, "skew"), []).append(eval_linear_probe(E1, y1, E2s, y2)["auroc"])
                bag.setdefault((sk, "clean"), []).append(eval_linear_probe(E1, y1, E2c, y2)["auroc"])
            u.log(f"  ubm {dname} sub{s:02d} done")
        dres = {}
        for sk in skews:
            sm, cl = u.bootstrap_ci(bag[(sk, "skew")]), u.bootstrap_ci(bag[(sk, "clean")])
            dres[sk] = {"auroc_skew": sm[0], "skew_ci95": sm[1:], "auroc_eval_clean": cl[0], "clean_ci95": cl[1:], "delta": sm[0] - cl[0], "agg_sri": u.agg_sri(sm[0], cl[0])}
        u.log(f"SUMMARY UBM {dname} (n={len(data)}): " + " | ".join(f"{sk}={dres[sk]['auroc_skew']:.3f}->{dres[sk]['auroc_eval_clean']:.3f}" for sk in skews))
        res["datasets"][dname] = {"n_subj": len(data), "summary": dres}
        u.save_json(out / "wave2h_ubm_results.json", res)

    # Sleep-EDF partial-skew curve
    data_sl = u.load_ds(root, "sleepedf")
    ps = [0.50, 0.70, 0.80, 0.90, 1.00]
    bag_c: dict[tuple[float, str], list[float]] = {}
    for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data_sl.items()):
        F1_05 = ubm.embed(bandpass(X1, 200.0, 0.5, 40.0), ch, fs=200.0)
        F1_10 = ubm.embed(bandpass(X1, 200.0, 1.0, 40.0), ch, fs=200.0)
        F2_05 = ubm.embed(bandpass(X2, 200.0, 0.5, 40.0), ch, fs=200.0)
        F2_10 = ubm.embed(bandpass(X2, 200.0, 1.0, 40.0), ch, fs=200.0)
        for p in ps:
            r1, r2 = np.random.default_rng(1000 * s + int(p * 100)), np.random.default_rng(2000 * s + int(p * 100))
            d1, d2 = r1.random(len(y1)), r2.random(len(y2))
            m1 = np.where(y1 == 1, d1 < p, d1 < (1.0 - p))
            m2s = np.where(y2 == 1, d2 < p, d2 < (1.0 - p))
            m2r = np.where(y2 == 1, d2 < (1.0 - p), d2 < p)
            F1m = np.where(m1[:, None], F1_10, F1_05)
            F2s = np.where(m2s[:, None], F2_10, F2_05)
            F2r = np.where(m2r[:, None], F2_10, F2_05)
            bag_c.setdefault((p, "same"), []).append(eval_linear_probe(F1m, y1, F2s, y2)["auroc"])
            bag_c.setdefault((p, "clean"), []).append(eval_linear_probe(F1m, y1, F2_05, y2)["auroc"])
            bag_c.setdefault((p, "rev"), []).append(eval_linear_probe(F1m, y1, F2r, y2)["auroc"])
    for p in ps:
        sm, cl, rv = u.bootstrap_ci(bag_c[(p, "same")]), u.bootstrap_ci(bag_c[(p, "clean")]), u.bootstrap_ci(bag_c[(p, "rev")])
        res["sleepedf_curve"][f"p={p:.2f}"] = {"same": sm[0], "same_ci95": sm[1:], "clean": cl[0], "clean_ci95": cl[1:], "rev": rv[0], "rev_ci95": rv[1:], "flip_gap": sm[0] - rv[0]}
    u.log("SLEEP CURVE UBM: " + " | ".join(f"p={p:.1f} {res['sleepedf_curve'][f'p={p:.2f}']['same']:.3f}/{res['sleepedf_curve'][f'p={p:.2f}']['rev']:.3f}" for p in ps))

    # 30-subject identity check
    data_mm = u.load_ds(root, "eegmmidb")
    F1s, s1s, F2s, s2s = [], [], [], []
    for s, ((X1, y1, ch), (X2, y2, _)) in sorted(data_mm.items()):
        F1s.append(ubm.embed(bandpass(X1, 200.0, 0.5, 40.0), ch, fs=200.0)); s1s.append(np.full(len(y1), s))
        F2s.append(ubm.embed(bandpass(X2, 200.0, 0.5, 40.0), ch, fs=200.0)); s2s.append(np.full(len(y2), s))
    F1, s1, F2, s2 = np.concatenate(F1s), np.concatenate(s1s), np.concatenate(F2s), np.concatenate(s2s)
    res["eegmmidb_identity"] = {"id_within": float(eval_cv_probe(F1, s1, n_splits=5)["acc"]), "id_xsess": float(eval_linear_probe(F1, s1, F2, s2)["acc"]), "n_subj": int(len(data_mm))}
    u.log(f"MMIDB_ID UBM (n={len(data_mm)}): {res['eegmmidb_identity']}")
    u.save_json(out / "wave2h_ubm_results.json", res)
    u.log("WAVE2H_UBM_DONE")


if __name__ == "__main__":
    main()
