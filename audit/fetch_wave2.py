"""Wave 2 data fetcher: BNCI 013-2015, BCI IV 2a, BCI IV 2b (3-ch wearable-like!), and nm001677 via public NEMAR S3."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import resample_to, bandpass
from fetch_data import fetch_bnci013, fetch_bci2a, log


def fetch_bci2b(root: Path) -> None:
    """BCI IV 2b (BNCI2014_004 via MOABB): 9 subjects, 3 EEG channels (C3, Cz, C4), L/R hand MI, unfiltered."""
    out = root / "bci2b"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        log("bci2b already prepared, skipping")
        return
    import mne
    mne.set_log_level("WARNING")
    from moabb.datasets import BNCI2014_004
    ds = BNCI2014_004()
    fs_out = 200.0
    label_map = {"left_hand": 0, "right_hand": 1}
    manifest = {"subjects": [], "fs": fs_out, "classes": label_map}
    for s in range(1, 10):
        data = ds.get_data(subjects=[s])[s]
        X1, y1, X2, y2, ch_names = [], [], [], [], None
        for sess_name, runs in data.items():
            # Sessions 0train/1train/2train -> train (1); 3test/4test -> test (2)
            is_test = ("test" in sess_name.lower()) or sess_name.startswith(("3", "4"))
            for _, raw in runs.items():
                raw = raw.copy().pick("eeg")
                if ch_names is None:
                    ch_names = list(raw.ch_names)
                fs = float(raw.info["sfreq"])
                events, eid = mne.events_from_annotations(raw, verbose=False)
                inv = {v: k for k, v in eid.items()}
                arr = raw.get_data() * 1e6
                L = int(round(4.0 * fs))
                for ev in events:
                    code = inv.get(int(ev[2]), "")
                    if code not in label_map:
                        continue
                    p0 = int(ev[0])
                    if p0 >= 0 and p0 + L <= arr.shape[1]:
                        seg = resample_to(arr[:, p0:p0 + L], fs, fs_out)
                        if seg.shape[1] >= 800:
                            (X2 if is_test else X1).append(seg[:, :800])
                            (y2 if is_test else y1).append(label_map[code])
        if X1 and X2:
            A, ya = np.stack(X1).astype(np.float32), np.asarray(y1, np.int64)
            B, yb = np.stack(X2).astype(np.float32), np.asarray(y2, np.int64)
            np.savez_compressed(out / f"sub{s:02d}_s1.npz", X=A, y=ya, ch=np.array(ch_names), fs=fs_out)
            np.savez_compressed(out / f"sub{s:02d}_s2.npz", X=B, y=yb, ch=np.array(ch_names), fs=fs_out)
            manifest["subjects"].append(s)
            log(f"bci2b sub{s:02d}: s1={A.shape}, s2={B.shape}, ch={ch_names}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("bci2b DONE")


def fetch_nm001677_s3(root: Path, max_subj: int = 8, max_mins: int = 12) -> None:
    """Download Lee et al. 2026 (nm001677) via nemar-py (fast CDN/S3) with fallback to AWS S3 --no-sign-request."""
    out = root / "nm001677"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        log("nm001677 already prepared, skipping")
        return
    # Strategy 1: nemar-py CLI / python package (worked at 105 MB/s for nm000135!)
    try:
        import nemar
        log(f"nm001677 trying nemar-py ({getattr(nemar, '__version__', '?')}) ...")
        r = subprocess.run(
            ["timeout", str(max_mins * 60), sys.executable, "-c",
             f"from nemar import download_dataset; download_dataset('nm001677', out_dir={str(out)!r})"],
            capture_output=True, text=True,
        )
        files = list(out.rglob("*.edf")) + list(out.rglob("*.set")) + list(out.rglob("*.vhdr"))
        if files:
            subjs = sorted(set(p.name for p in out.rglob("sub-*") if p.is_dir()))
            (out / "manifest.json").write_text(json.dumps({"skipped": False, "via": "nemar-py", "subjects": subjs, "n_files": len(files)}, indent=2))
            log(f"nm001677 DONE via nemar-py ({len(subjs)} subjects, {len(files)} files)")
            return
        log(f"nm001677 nemar-py no files (rc={r.returncode}): {(r.stderr or r.stdout)[-300:]}")
    except Exception as e:
        log(f"nm001677 nemar-py unavailable: {e}")

    # Strategy 2: GitHub metadata + direct file check
    t0 = time.time()
    r = subprocess.run(
        ["aws", "s3", "ls", "s3://nemar/nm001677/", "--no-sign-request"],
        capture_output=True, text=True, timeout=60,
    )
    if r.returncode != 0:
        reason = f"s3 ls failed: {r.stderr.strip()[:200]}"
        log(f"nm001677 {reason}")
        (out / "manifest.json").write_text(json.dumps({"skipped": True, "reason": reason}))
        return
    subjs = []
    for line in r.stdout.splitlines():
        parts = line.strip().split()
        if parts and parts[0] == "PRE" and parts[1].startswith("sub-"):
            subjs.append(parts[1].rstrip("/"))
    subjs = sorted(subjs)[:max_subj]
    log(f"nm001677 S3 found {len(subjs)} subjects: {subjs}")
    saved = []
    for meta in ("participants.tsv", "dataset_description.json"):
        subprocess.run(["aws", "s3", "cp", f"s3://nemar/nm001677/{meta}", str(out / meta), "--no-sign-request", "--quiet"])
    for sub in subjs:
        if (time.time() - t0) / 60 > max_mins:
            log(f"nm001677 hit {max_mins} min cap; keeping {len(saved)} subjects")
            break
        sr = subprocess.run(
            ["aws", "s3", "cp", f"s3://nemar/nm001677/{sub}/", str(out / sub), "--recursive", "--no-sign-request", "--quiet"],
            timeout=180,
        )
        if sr.returncode == 0 and (out / sub).exists():
            saved.append(sub)
            log(f"nm001677 {sub} OK")
    (out / "manifest.json").write_text(json.dumps({"skipped": len(saved) == 0, "subjects": saved}, indent=2))
    log(f"nm001677 DONE ({len(saved)} subjects)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="bnci013,bci2a,bci2b,nm001677")
    args = ap.parse_args()
    root = Path(args.root); root.mkdir(parents=True, exist_ok=True)
    todo = set(x.strip() for x in args.only.split(","))
    if "bnci013" in todo:
        fetch_bnci013(root)
    if "bci2a" in todo:
        fetch_bci2a(root)
    if "bci2b" in todo:
        fetch_bci2b(root)
    if "nm001677" in todo:
        fetch_nm001677_s3(root)
