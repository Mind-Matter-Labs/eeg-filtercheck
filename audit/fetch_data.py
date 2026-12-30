"""Download & prepare Wave 1 datasets into clean NPZ files (all public, ungated).

1. BNCI 013-2015 (ErrP, 6 subjects, 2 sessions, 64 ch) -> data/bnci013/
2. BCI IV 2a (BNCI2014_001 via MOABB, 9 subjects, 2 sessions, 22 ch) -> data/bci2a/
3. Lee et al. 2026 (nm001677, NEMAR 5-device consumer vs research) -> data/nm001677/ (best effort, capped!)

Usage: python fetch_data.py DATA_ROOT [--only bnci013,bci2a,nm001677] [--nm_max_subj 10]
"""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import resample_to, bandpass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_bnci013(root: Path) -> None:
    """Download BNCI 013-2015 .mat files and save 0-1.0 s epochs @ 200 Hz (raw, un-rereferenced!)."""
    out = root / "bnci013"
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / "raw"
    raw_dir.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        log("bnci013 already prepared, skipping")
        return
    from pymatreader import read_mat
    base = "http://bnci-horizon-2020.eu/database/data-sets/013-2015/Subject{:02d}_s{}.mat"
    CORRECT, ERROR = {5, 10}, {6, 9}
    fs_out = 200.0
    # 4-ch frontal/ear subset for P1 leak comparison
    keep_names = ["F7", "T7", "F8", "T8"]
    manifest = {"subjects": [], "fs": fs_out, "subset": keep_names}
    for s in range(1, 7):
        for sess in (1, 2):
            p = raw_dir / f"Subject{s:02d}_s{sess}.mat"
            if not p.exists():
                url = base.format(s, sess)
                log(f"downloading {url}")
                subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(p), url], check=True)
            m = read_mat(str(p))
            runs = m["run"]
            if not isinstance(runs, list):
                runs = [runs]
            X_all, y_all, ch_names = [], [], None
            for r in runs:
                eeg = np.asarray(r["eeg"], np.float64)
                h = r["header"]
                fs = float(h["SampleRate"])
                ch = [str(c) for c in h["Label"][:64]]
                if ch_names is None:
                    ch_names = ch
                eeg = eeg[:, :64].T  # (64, T) in uV typically
                # Store raw continuous bandpass 0.5-40 Hz WITHOUT CAR so we can test CAR-leak vs local reref!
                eeg_f = bandpass(eeg, fs, 0.5, 40.0)
                pos = np.asarray(h["EVENT"]["POS"]).astype(int).ravel()
                typ = np.asarray(h["EVENT"]["TYP"]).astype(int).ravel()
                L = int(round(1.0 * fs))
                for p0, t0 in zip(pos, typ):
                    if t0 in (CORRECT | ERROR) and p0 >= 0 and p0 + L <= eeg_f.shape[1]:
                        seg = resample_to(eeg_f[:, p0:p0 + L], fs, fs_out)
                        if seg.shape[1] >= 200:
                            X_all.append(seg[:, :200])
                            y_all.append(int(t0 in ERROR))
            X = np.stack(X_all).astype(np.float32)  # (N, 64, 200)
            y = np.asarray(y_all, np.int64)
            np.savez_compressed(out / f"sub{s:02d}_s{sess}.npz", X=X, y=y, ch=np.array(ch_names), fs=fs_out)
            log(f"bnci013 sub{s:02d}_s{sess}: X={X.shape}, err_rate={y.mean():.3f}, abs_med={np.median(np.abs(X)):.2f}")
            # Remove huge raw .mat after extracting to keep disk lean
            p.unlink(missing_ok=True)
        manifest["subjects"].append(s)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("bnci013 DONE")


def fetch_bci2a(root: Path) -> None:
    """Download BCI IV 2a (BNCI2014_001) via MOABB; save 4 s MI trials (0.5-4.5 s post-cue) @ 200 Hz, raw unfiltered."""
    out = root / "bci2a"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        log("bci2a already prepared, skipping")
        return
    import mne
    mne.set_log_level("WARNING")
    from moabb.datasets import BNCI2014_001
    ds = BNCI2014_001()
    fs_out = 200.0
    label_map = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}
    manifest = {"subjects": [], "fs": fs_out, "classes": label_map}
    for s in range(1, 10):
        data = ds.get_data(subjects=[s])[s]
        for sess_name, runs in data.items():
            sess_idx = 1 if "train" in sess_name.lower() or "0" in sess_name else 2
            Xs, ys, ch_names = [], [], None
            for rname, raw in runs.items():
                raw = raw.copy().pick("eeg")
                if ch_names is None:
                    ch_names = list(raw.ch_names)
                fs = float(raw.info["sfreq"])
                events, eid = mne.events_from_annotations(raw, verbose=False)
                arr = raw.get_data() * 1e6  # V -> uV
                t0_off = int(round(0.0 * fs))
                t_len = int(round(4.0 * fs))
                # Map event IDs to class 0..3
                inv = {v: k for k, v in eid.items()}
                for ev in events:
                    code = inv.get(int(ev[2]), "")
                    if code not in label_map:
                        continue
                    p0 = int(ev[0]) + t0_off
                    if p0 >= 0 and p0 + t_len <= arr.shape[1]:
                        seg = resample_to(arr[:, p0:p0 + t_len], fs, fs_out)
                        if seg.shape[1] >= 800:
                            Xs.append(seg[:, :800])
                            ys.append(label_map[code])
            if not Xs:
                continue
            X = np.stack(Xs).astype(np.float32)  # (N, 22, 800) in uV, UNFILTERED so P2 can inject HPF/notch skew!
            y = np.asarray(ys, np.int64)
            np.savez_compressed(out / f"sub{s:02d}_s{sess_idx}.npz", X=X, y=y, ch=np.array(ch_names), fs=fs_out)
            log(f"bci2a sub{s:02d}_s{sess_idx} ({sess_name}): X={X.shape}, abs_med={np.median(np.abs(X)):.2f} uV")
        manifest["subjects"].append(s)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("bci2a DONE")


def fetch_nm001677(root: Path, max_subj: int = 10, max_mins: int = 18) -> None:
    """Best-effort download of Lee et al. 2026 (nm001677, 5-device dataset) via NEMAR direct HTTPS."""
    out = root / "nm001677"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        log("nm001677 already prepared, skipping")
        return
    t_start = time.time()
    base = "https://data.nemar.org/nm001677/v1.0.0"
    try:
        idx_html = urllib.request.urlopen(f"{base}/", timeout=30).read().decode("utf-8", "ignore")
    except Exception as e:
        log(f"nm001677 unreachable ({e}); writing skipped manifest")
        (out / "manifest.json").write_text(json.dumps({"skipped": True, "reason": str(e)}))
        return
    subjs = sorted(set(re.findall(r'href="(sub-[^"/]+)/"', idx_html)))[:max_subj]
    if not subjs:
        log("nm001677: no sub-* links found at root; trying latest/")
        base = "https://data.nemar.org/nm001677/latest"
        try:
            idx_html = urllib.request.urlopen(f"{base}/", timeout=30).read().decode("utf-8", "ignore")
            subjs = sorted(set(re.findall(r'href="(sub-[^"/]+)/"', idx_html)))[:max_subj]
        except Exception as e:
            (out / "manifest.json").write_text(json.dumps({"skipped": True, "reason": str(e)}))
            return
    log(f"nm001677 found {len(subjs)} subjects to fetch (cap {max_mins} min): {subjs[:5]}...")
    saved = []
    # Also fetch participants.tsv if present
    for meta in ("participants.tsv", "dataset_description.json"):
        try:
            urllib.request.urlretrieve(f"{base}/{meta}", out / meta)
        except Exception:
            pass
    for sub in subjs:
        if (time.time() - t_start) / 60 > max_mins:
            log(f"nm001677 hit {max_mins} min download cap; stopping with {len(saved)} subjects")
            break
        sdir = out / sub
        sdir.mkdir(exist_ok=True)
        try:
            sh = urllib.request.urlopen(f"{base}/{sub}/", timeout=20).read().decode("utf-8", "ignore")
            subdirs = sorted(set(re.findall(r'href="(ses-[^"/]+)/"', sh))) or ["."]
            n_files = 0
            for sd in subdirs:
                eeg_url = f"{base}/{sub}/eeg" if sd == "." else f"{base}/{sub}/{sd}/eeg"
                local_eeg = sdir / "eeg" if sd == "." else sdir / sd / "eeg"
                try:
                    eh = urllib.request.urlopen(f"{eeg_url}/", timeout=20).read().decode("utf-8", "ignore")
                except Exception:
                    continue
                files = sorted(set(re.findall(r'href="([^"]+\.(?:edf|set|fdt|tsv|json|bdf|vhdr|eeg|vmrk))"', eh)))
                local_eeg.mkdir(parents=True, exist_ok=True)
                for fn in files:
                    dest = local_eeg / fn
                    if not dest.exists():
                        r = subprocess.run(["curl", "-sfL", "--max-time", "90", "--retry", "2", "-o", str(dest), f"{eeg_url}/{fn}"])
                        if r.returncode == 0:
                            n_files += 1
            if n_files:
                saved.append(sub)
                log(f"nm001677 {sub}: {n_files} files")
        except Exception as e:
            log(f"nm001677 {sub} err: {e}")
    (out / "manifest.json").write_text(json.dumps({"skipped": len(saved) == 0, "base": base, "subjects": saved}, indent=2))
    log(f"nm001677 DONE ({len(saved)} subjects)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="bnci013,bci2a,nm001677")
    ap.add_argument("--nm_max_subj", type=int, default=10)
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    todo = set(x.strip() for x in args.only.split(","))
    if "bnci013" in todo:
        fetch_bnci013(root)
    if "bci2a" in todo:
        fetch_bci2a(root)
    if "nm001677" in todo:
        fetch_nm001677(root, max_subj=args.nm_max_subj)
