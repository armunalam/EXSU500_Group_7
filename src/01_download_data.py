"""Step 1: download the UPenn-GBM and UCSF-PDGM clinical CSVs from TCIA.

Only the clinical tables are downloaded (a few KB each); no imaging.
Files go to data/raw/ (gitignored). A manifest with SHA-256 hashes and the
download date is written next to them so the exact inputs can be checked.

Usage:
    python src/01_download_data.py           # skip files that already exist
    python src/01_download_data.py --force   # re-download everything
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone

from config import DATA_RAW, DATASETS, TCIA_BASE


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "EXSU500-Group7/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    if not data:
        raise RuntimeError(f"Empty response from {url}")
    dest.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, meta in DATASETS.items():
        url = TCIA_BASE + meta["file"]
        dest = DATA_RAW / meta["file"]
        if dest.exists() and not args.force:
            print(f"[skip] {dest.name} already present")
        else:
            print(f"[get ] {url}")
            try:
                download(url, dest)
            except Exception as e:  # network errors, 404s
                sys.exit(f"Failed to download {url}: {e}\n"
                         f"Download it manually from {meta['collection']} into {DATA_RAW}")
        manifest[name] = {
            "file": meta["file"],
            "url": url,
            "collection": meta["collection"],
            "licence": meta["licence"],
            "bytes": dest.stat().st_size,
            "sha256": sha256(dest),
        }
        print(f"       {dest.stat().st_size:,} bytes  sha256={manifest[name]['sha256'][:12]}…")

    manifest["_downloaded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (DATA_RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Manifest written to {DATA_RAW / 'manifest.json'}")


if __name__ == "__main__":
    main()
