"""
Download the ATLAS Open Data 13 TeV samples (2020 release) for the
Higgs -> ZZ -> 4 leptons analysis: real collision data and Monte Carlo simulations.

Usage (from anywhere):
    python scripts/download_data.py                 # download everything
    python scripts/download_data.py --only data     # real collisions only
    python scripts/download_data.py --only signal   # signal simulations only
    python scripts/download_data.py --list          # show what would be downloaded
    python scripts/download_data.py --check         # open each file with uproot afterwards

Files are saved to <repo>/data/ (next to scripts/, and listed in .gitignore).
Source: https://opendata.cern.ch/record/15005
"""

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

# data/ lives at the repo root, one level above scripts/, wherever the script is run from
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# Servers hosting the files, tried in order until one works.
# Each entry: (base_url, uses_subfolders)
#   - The CERN Open Data record keeps all files together: .../files/data_A.4lep.root
#   - The ATLAS server splits them into folders:          .../4lep/Data/data_A.4lep.root
BASE_URLS = [
    ("https://opendata.cern.ch/record/15005/files/", False),
    ("https://opendata.cern.ch/eos/opendata/atlas/OutreachDatasets/2020-01-22/4lep/", True),
    ("https://atlas-opendata.web.cern.ch/atlas-opendata/samples/2020/4lep/", True),
]

# Real 2016 collisions (unlabelled): only used at the end, to look for the peak
DATA = ["data_A", "data_B", "data_C", "data_D"]

# Monte Carlo simulations: name -> DSID (ATLAS dataset identifier)
SIGNAL = {  # 125 GeV Higgs decaying to ZZ -> 4 leptons
    "ggH125_ZZ4lep": 345060,
    "VBFH125_ZZ4lep": 344235,
    "WH125_ZZ4lep": 341964,
    "ZH125_ZZ4lep": 341947,
}
BACKGROUND = {  # processes that leave a similar signature
    "llll": 363490,       # ZZ -> 4 leptons (main background)
    "Zee": 361106,        # Z + jets
    "Zmumu": 361107,
    "ttbar_lep": 410000,  # top-quark pairs
}


def file_list(only=None):
    """Return a list of (group, file_name, path_with_subfolder)."""
    files = []
    if only in (None, "data"):
        for name in DATA:
            f = f"{name}.4lep.root"
            files.append(("data", f, "Data/" + f))
    for group, samples in (("signal", SIGNAL), ("background", BACKGROUND)):
        if only in (None, group):
            for name, dsid in samples.items():
                f = f"mc_{dsid}.{name}.4lep.root"
                files.append((group, f, "MC/" + f))
    return files


def download(subfolder_path, target):
    """Try each server in BASE_URLS until one works. Skip files already downloaded."""
    if target.exists() and target.stat().st_size > 0:
        print(f"  already exists, skipping: {target.name}")
        return True

    partial = target.with_suffix(target.suffix + ".part")
    for base, uses_subfolders in BASE_URLS:
        url = base + (subfolder_path if uses_subfolders else target.name)
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(partial, "wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, desc=target.name, leave=False
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            partial.rename(target)  # only renamed once the download is complete
            print(f"  downloaded from {base}")
            return True
        except requests.RequestException as e:
            partial.unlink(missing_ok=True)
            print(f"  failed {url}\n    ({e})")
    print(f"  ERROR: no server has {target.name}")
    return False


def check(path):
    """Open the file with uproot and count the collisions in the 'mini' tree."""
    import uproot

    with uproot.open(path) as f:
        n = f["mini"].num_entries
    print(f"  {path.name}: {n:,} collisions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["data", "signal", "background"], help="download a single group")
    parser.add_argument("--list", action="store_true", help="show the files without downloading them")
    parser.add_argument("--check", action="store_true", help="open each file with uproot afterwards")
    args = parser.parse_args()

    files = file_list(args.only)

    if args.list:
        for group, name, _ in files:
            print(f"[{group:10}] {name}\n             {BASE_URLS[0][0] + name}")
        return

    failed = []
    for group, name, subfolder_path in files:
        folder = DATA_DIR / group
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[{group}] {name}")
        if not download(subfolder_path, folder / name):
            failed.append(name)

    if args.check:
        print("\nChecking files:")
        for group, name, _ in files:
            path = DATA_DIR / group / name
            if path.exists():
                check(path)

    if failed:
        print(f"\n{len(failed)} file(s) could not be downloaded: {', '.join(failed)}")
        print("Check their exact names at https://opendata.cern.ch/record/15005")
        print("('Files and indexes' section) and fix them in SIGNAL or BACKGROUND.")
        sys.exit(1)
    print("\nAll files downloaded to", DATA_DIR)


if __name__ == "__main__":
    main()
