"""
Reproducible MD5-verified downloader for the five public Zenodo experimental datasets
used in studies/NonHermitianUnfolding (total ~2.4 GB compressed, ~32 GB unpacked).

Usage:
    python3 src/download_zenodo_data.py
"""

import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = STUDY_DIR / "data" / "manifest.json"
RAW_DIR = STUDY_DIR / "raw_data"

TARGETS = [
    ("Td_MoTe2", "4632480", "201905_MoTe2.nxs"),
    ("1T_TiSe2", "17813602", "data for zenodo.zip"),
    ("Au_WSe2", "7441232", "trARPES.zip"),
    ("Au_WSe2", "7441232", "FED.zip"),
    ("2H_MoTe2", "15791674", "Zenodo.tar.xz"),
    ("MoS2_FED", "14971881", "measurement_1.hdf5"),
    ("MoS2_FED", "14971881", "nonthermal_phonon_temperature.tar.gz"),
    ("MoS2_FED", "14971881", "simulated_diffuse_scattering.tar.gz"),
    ("MoS2_FED", "14971881", "measurement_1_metadata.txt"),
    ("MoS2_FED", "14971881", "description_of_simulation.txt"),
]


def download_one(item, manifest):
    sub, rid, fname = item
    ddir = RAW_DIR / sub
    ddir.mkdir(parents=True, exist_ok=True)
    safe_name = fname.replace(" ", "_")
    out_path = ddir / safe_name
    fentry = next(x for x in manifest[rid]["files"] if x["key"] == fname)
    url = fentry["url"]
    expected_md5 = fentry["checksum"].replace("md5:", "") if fentry["checksum"].startswith("md5:") else ""
    t0 = time.time()
    cmd = ["curl", "-sS", "-L", "-f", "--retry", "3", "-o", str(out_path), url]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return (sub, safe_name, "FAIL", res.stderr.strip())
    h = hashlib.md5()
    with open(out_path, "rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    got = h.hexdigest()
    ok = (not expected_md5) or (got == expected_md5)
    sz = os.path.getsize(out_path) / 1e6
    return (sub, safe_name, "OK" if ok else f"MD5_MISMATCH({got}!={expected_md5})", f"{sz:.1f} MB in {time.time()-t0:.1f}s")


def main():
    with open(MANIFEST_PATH) as fp:
        manifest = json.load(fp)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(lambda it: download_one(it, manifest), TARGETS):
            print(res, flush=True)


if __name__ == "__main__":
    main()
