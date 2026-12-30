"""Fast Wave 2h fetcher using PhysioNet's public AWS S3 mirror (s3://physionet-open/, UNSIGNED, ~500 MB/s in us-east-1!):

  1. sleepedf: n=20 subjects, cross-night Night 1 -> Night 2, 2-ch ['Fpz', 'Pz'],
     binary Wake (0) vs N2/N3 slow-wave sleep (1), 4-second epochs @ 200 Hz -> (N, 2, 800).
  2. eegmmidb: n=30 subjects, 64-ch, cross-run [3,4,7,8] -> [11,12],
     binary left vs right fist motor task, 2-second epochs @ 200 Hz -> (N, 64, 400).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import resample_to


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _unsigned_s3():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))


def fetch_sleepedf(root: Path, n_subj: int = 20, max_per_class: int = 100) -> None:
    import mne
    mne.set_log_level("ERROR")
    out = root / "sleepedf"
    out.mkdir(parents=True, exist_ok=True)
    s3 = _unsigned_s3()
    bucket = "physionet-open"
    prefix = "sleep-edfx/1.0.0/sleep-cassette/"

    # List once so we match exact hypnogram suffix letters (EC, EH, EG, etc.)
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    log(f"sleepedf S3 index: {len(keys)} files")

    ch_names_out = ["Fpz", "Pz"]
    wake_keys = {"Sleep stage W"}
    sleep_keys = {"Sleep stage 2", "Sleep stage 3", "Sleep stage 4"}
    done = []

    with tempfile.TemporaryDirectory(prefix="sleepedf_") as tmp:
        td = Path(tmp)
        for s in range(n_subj):
            p1, p2 = out / f"sub{s:02d}_s1.npz", out / f"sub{s:02d}_s2.npz"
            if p1.exists() and p2.exists():
                done.append(s)
                continue
            saved = []
            try:
                for ri, night in enumerate((1, 2)):
                    stem = f"SC4{s:02d}{night}"
                    psg_k = [k for k in keys if f"/{stem}E0-PSG.edf" in k]
                    hyp_k = [k for k in keys if f"/{stem}" in k and k.endswith("-Hypnogram.edf")]
                    if not psg_k or not hyp_k:
                        log(f"sleepedf sub{s:02d} n{night}: missing S3 keys")
                        break
                    psg_f = td / Path(psg_k[0]).name
                    hyp_f = td / Path(hyp_k[0]).name
                    s3.download_file(bucket, psg_k[0], str(psg_f))
                    s3.download_file(bucket, hyp_k[0], str(hyp_f))

                    raw = mne.io.read_raw_edf(str(psg_f), preload=True, verbose=False)
                    picks = [c for c in ("EEG Fpz-Cz", "EEG Pz-Oz") if c in raw.ch_names]
                    if len(picks) < 2:
                        break
                    raw.pick(picks)
                    annot = mne.read_annotations(str(hyp_f))
                    fs0 = float(raw.info["sfreq"])
                    data = raw.get_data() * 1e6

                    rng = np.random.default_rng(100 * s + ri)
                    X_w, X_n = [], []
                    for onset, dur, desc in zip(annot.onset, annot.duration, annot.description):
                        if desc not in wake_keys and desc not in sleep_keys:
                            continue
                        n_blk = max(1, int(round(dur / 30.0)))
                        for b in range(n_blk):
                            t0 = int((onset + b * 30.0 + 13.0) * fs0)
                            t1 = t0 + int(4.0 * fs0)
                            if t1 > data.shape[1] or t0 < 0:
                                continue
                            ep = data[:, t0:t1].astype(np.float32)
                            if not np.isfinite(ep).all() or ep.std() < 1e-3:
                                continue
                            (X_w if desc in wake_keys else X_n).append(ep)
                    psg_f.unlink(missing_ok=True)
                    hyp_f.unlink(missing_ok=True)
                    if len(X_w) < 20 or len(X_n) < 20:
                        log(f"sleepedf sub{s:02d} n{night}: too few epochs ({len(X_w)}, {len(X_n)})")
                        break
                    k = min(max_per_class, len(X_w), len(X_n))
                    iw = rng.choice(len(X_w), size=k, replace=False)
                    in_ = rng.choice(len(X_n), size=k, replace=False)
                    X = np.stack([X_w[i] for i in iw] + [X_n[i] for i in in_], axis=0)
                    y = np.concatenate([np.zeros(k, np.int64), np.ones(k, np.int64)])
                    perm = rng.permutation(len(y))
                    X, y = X[perm], y[perm]
                    X = np.stack([resample_to(ep, fs0, 200.0) for ep in X], axis=0)
                    X = X[:, :, :800] if X.shape[-1] >= 800 else np.concatenate([X, np.zeros((X.shape[0], X.shape[1], 800 - X.shape[-1]), np.float32)], axis=-1)
                    np.savez_compressed(out / f"sub{s:02d}_s{night}.npz", X=X, y=y, ch=np.array(ch_names_out, dtype=object))
                    saved.append(X.shape)
                if len(saved) == 2:
                    done.append(s)
                    log(f"sleepedf sub{s:02d}: s1={saved[0]}, s2={saved[1]}")
            except Exception as e:
                log(f"sleepedf sub{s:02d} FAIL: {e}")
    (out / "manifest.json").write_text(json.dumps({"dataset": "sleepedf", "subjects": done, "fs": 200.0}, indent=2))
    log(f"sleepedf DONE: {len(done)} subjects")


def fetch_eegmmidb(root: Path, n_subj: int = 30) -> None:
    import mne
    from mne.datasets import eegbci
    mne.set_log_level("ERROR")
    out = root / "eegmmidb"
    out.mkdir(parents=True, exist_ok=True)
    s3 = _unsigned_s3()
    bucket = "physionet-open"
    done = []

    def load_runs(td: Path, subj: int, runs: list[int]):
        raws = []
        for r in runs:
            fn = f"S{subj:03d}R{r:02d}.edf"
            fp = td / fn
            s3.download_file(bucket, f"eegmmidb/1.0.0/S{subj:03d}/{fn}", str(fp))
            raws.append(mne.io.read_raw_edf(str(fp), preload=True, verbose=False))
            fp.unlink(missing_ok=True)
        raw = mne.concatenate_raws(raws)
        eegbci.standardize(raw)
        raw.pick("eeg")
        events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1}, verbose=False)
        ep = mne.Epochs(raw, events, event_id={"T1": 0, "T2": 1}, tmin=0.5, tmax=2.5 - 1.0 / raw.info["sfreq"],
                        baseline=None, preload=True, verbose=False)
        X = (ep.get_data() * 1e6).astype(np.float32)
        y = ep.events[:, 2].astype(np.int64)
        fs0 = float(raw.info["sfreq"])
        X = np.stack([resample_to(x, fs0, 200.0) for x in X], axis=0)
        X = X[:, :, :400] if X.shape[-1] >= 400 else np.concatenate([X, np.zeros((X.shape[0], X.shape[1], 400 - X.shape[-1]), np.float32)], axis=-1)
        return X, y, list(raw.ch_names)

    with tempfile.TemporaryDirectory(prefix="mmidb_") as tmp:
        td = Path(tmp)
        for s in range(1, n_subj + 1):
            p1, p2 = out / f"sub{s:02d}_s1.npz", out / f"sub{s:02d}_s2.npz"
            if p1.exists() and p2.exists():
                done.append(s)
                continue
            try:
                X1, y1, ch1 = load_runs(td, s, [3, 4, 7, 8])
                X2, y2, ch2 = load_runs(td, s, [11, 12])
                if len(y1) < 20 or len(y2) < 10 or len(np.unique(y1)) < 2 or len(np.unique(y2)) < 2:
                    log(f"eegmmidb sub{s:02d}: insufficient trials ({len(y1)}, {len(y2)})")
                    continue
                np.savez_compressed(p1, X=X1, y=y1, ch=np.array(ch1, dtype=object))
                np.savez_compressed(p2, X=X2, y=y2, ch=np.array(ch2, dtype=object))
                done.append(s)
                log(f"eegmmidb sub{s:02d}: s1={X1.shape}, s2={X2.shape}, nch={len(ch1)}")
            except Exception as e:
                log(f"eegmmidb sub{s:02d} FAIL: {e}")
    (out / "manifest.json").write_text(json.dumps({"dataset": "eegmmidb", "subjects": done, "fs": 200.0}, indent=2))
    log(f"eegmmidb DONE: {len(done)} subjects")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="sleepedf,eegmmidb")
    ap.add_argument("--n_sleep", type=int, default=20)
    ap.add_argument("--n_mmidb", type=int, default=30)
    args = ap.parse_args()
    root = Path(args.root)
    only = set(args.only.split(","))
    if "sleepedf" in only:
        fetch_sleepedf(root, args.n_sleep)
    if "eegmmidb" in only:
        fetch_eegmmidb(root, args.n_mmidb)


if __name__ == "__main__":
    main()
