"""
Download the ATLAS Open Data 13 TeV samples (2020 release) for the Higgs analysis,
in two channels:
    4lep : H -> ZZ -> 4 leptons    (record https://opendata.cern.ch/record/15005)
    yy   : H -> two photons        (record https://opendata.cern.ch/record/15006)

Usage (from anywhere):
    python scripts/download_data.py                        # both channels, everything
    python scripts/download_data.py --channel 4lep         # 4 leptons only
    python scripts/download_data.py --channel yy           # two photons only
    python scripts/download_data.py --only signal          # one group (data / signal / background)
    python scripts/download_data.py --list                 # show what would be downloaded
    python scripts/download_data.py --check                # open each file with uproot afterwards

Files are saved to <repo>/data/<channel>/<group>/ (data/ is in .gitignore).
Note: the two-photon channel has no background simulations. Its background is
estimated from real data (sidebands / a fit of the diphoton mass), not from MC.
"""

import argparse
import shutil
import sys
from pathlib import Path

import requests
from tqdm import tqdm

# data/ lives at the repo root, one level above scripts/, wherever the script is run from
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

EOS = "https://opendata.cern.ch/eos/opendata/atlas/OutreachDatasets/2020-01-22/"
ATLAS = "https://atlas-opendata.web.cern.ch/atlas-opendata/samples/2020/"

# Real 2016 collisions (unlabelled), 4 data-taking periods. Same names in both channels.
DATA_PERIODS = ["data_A", "data_B", "data_C", "data_D"]

CHANNELS = {
    "4lep": {
        "suffix": "4lep",  # file names end in .4lep.root
        # Servers tried in order: (base_url, uses_Data/MC_subfolders)
        "servers": [
            ("https://opendata.cern.ch/record/15005/files/", False),
            (EOS + "4lep/", True),
            (ATLAS + "4lep/", True),
        ],
        # Monte Carlo simulations: name -> DSID (ATLAS dataset identifier)
        "signal": {  # 125 GeV Higgs -> ZZ -> 4 leptons
            "ggH125_ZZ4lep": 345060,
            "VBFH125_ZZ4lep": 344235,
            "WH125_ZZ4lep": 341964,
            "ZH125_ZZ4lep": 341947,
        },
        "background": {  # processes that also give 4 leptons
            "llll": 363490,       # ZZ -> 4 leptons (main background)
            "Zee": 361106,        # Z + jets
            "Zmumu": 361107,
            "ttbar_lep": 410000,  # top-quark pairs
        },
    },
    "yy": {
        "suffix": "GamGam",  # file names end in .GamGam.root
        "servers": [
            ("https://opendata.cern.ch/record/15006/files/", False),
            (EOS + "GamGam/", True),
            (ATLAS + "GamGam/", True),
        ],
        "signal": {  # 125 GeV Higgs -> two photons
            "ggH125_gamgam": 343981,
            "VBFH125_gamgam": 345041,
            "WpH125J_Wincl_gamgam": 345318,   # DSID not verified: check record 15006 if it fails
            "ZH125J_Zincl_gamgam": 345319,   # DSID not verified: check record 15006 if it fails
            "ttH125_gamgam": 341081,
        },
        "background": {},  # none: background is estimated from real data
    },
}

GROUPS = ["data", "signal", "background"]


def file_list(channels, only=None):
    """Return a list of (channel, group, file_name, path_with_subfolder)."""
    files = []
    for ch in channels:
        cfg = CHANNELS[ch]
        suffix = cfg["suffix"]
        if only in (None, "data"):
            for name in DATA_PERIODS:
                f = f"{name}.{suffix}.root"
                files.append((ch, "data", f, "Data/" + f))
        for group in ("signal", "background"):
            if only in (None, group):
                for name, dsid in cfg[group].items():
                    f = f"mc_{dsid}.{name}.{suffix}.root"
                    files.append((ch, group, f, "MC/" + f))
    return files


def download(channel, subfolder_path, target):
    """Try each server of the channel until one works. Skip files already downloaded."""
    if target.exists() and target.stat().st_size > 0:
        print(f"  already exists, skipping: {target.name}")
        return True

    partial = target.with_suffix(target.suffix + ".part")
    for base, uses_subfolders in CHANNELS[channel]["servers"]:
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


def migrate_old_layout():
    """Move 4-lepton files from the old layout data/<group>/ to data/4lep/<group>/."""
    for group in GROUPS:
        old = DATA_DIR / group
        if not old.is_dir():
            continue
        old_files = list(old.glob("*.4lep.root"))
        if not old_files:
            continue
        new = DATA_DIR / "4lep" / group
        new.mkdir(parents=True, exist_ok=True)
        for f in old_files:
            shutil.move(str(f), new / f.name)
        print(f"Moved {len(old_files)} file(s) from data/{group}/ to data/4lep/{group}/")
        if not any(old.iterdir()):
            old.rmdir()


def check(path):
    """Open the file with uproot and count the collisions in the 'mini' tree."""
    import uproot

    with uproot.open(path) as f:
        n = f["mini"].num_entries
    print(f"  {path.parent.parent.name}/{path.parent.name}/{path.name}: {n:,} collisions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channel", choices=["4lep", "yy", "both"], default="both",
                        help="which Higgs channel to download (default: both)")
    parser.add_argument("--only", choices=GROUPS, help="download a single group")
    parser.add_argument("--list", action="store_true", help="show the files without downloading them")
    parser.add_argument("--check", action="store_true", help="open each file with uproot afterwards")
    args = parser.parse_args()

    channels = ["4lep", "yy"] if args.channel == "both" else [args.channel]
    files = file_list(channels, args.only)

    if args.list:
        for ch, group, name, _ in files:
            base = CHANNELS[ch]["servers"][0][0]
            print(f"[{ch:4} | {group:10}] {name}\n                     {base + name}")
        if "yy" in channels and args.only == "background":
            print("(the two-photon channel has no background simulations)")
        return

    migrate_old_layout()

    failed = []
    for ch, group, name, subfolder_path in files:
        folder = DATA_DIR / ch / group
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[{ch} | {group}] {name}")
        if not download(ch, subfolder_path, folder / name):
            failed.append(name)

    if args.check:
        print("\nChecking files:")
        for ch, group, name, _ in files:
            path = DATA_DIR / ch / group / name
            if path.exists():
                check(path)

    if failed:
        print(f"\n{len(failed)} file(s) could not be downloaded: {', '.join(failed)}")
        print("Check their exact names on the record page ('Files and indexes' section):")
        print("  4 leptons: https://opendata.cern.ch/record/15005")
        print("  photons:   https://opendata.cern.ch/record/15006")
        print("and fix the DSID or name in CHANNELS at the top of this script.")
        sys.exit(1)
    print("\nAll files downloaded to", DATA_DIR)


if __name__ == "__main__":
    main()