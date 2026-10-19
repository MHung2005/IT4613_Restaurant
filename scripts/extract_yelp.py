"""Extract the Yelp Open Dataset JSON files from the downloaded archive.

The download is a .zip that wraps ``yelp_dataset.tar`` (which may itself be
gzip-compressed). Both layers are streamed, so the inner tar is never written
to disk.

Usage:
    python -I scripts/extract_yelp.py <path/to/Yelp-JSON.zip> <output_dir>
"""

from __future__ import annotations

import sys
import tarfile
import time
import zipfile
from pathlib import Path


def main(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        inner = [n for n in zf.namelist() if n.endswith(".tar") and not n.startswith("__MACOSX")]
        if len(inner) != 1:
            raise SystemExit(f"Expected exactly one .tar inside the zip, found: {inner}")
        for name in zf.namelist():
            if name.endswith(".pdf") and not name.startswith("__MACOSX"):
                (out_dir / Path(name).name).write_bytes(zf.read(name))

        with zf.open(inner[0]) as raw:
            is_gzip = raw.read(2) == b"\x1f\x8b"
        print(f"inner archive: {inner[0]} (gzip={is_gzip})", flush=True)

        start = time.time()
        with zf.open(inner[0]) as raw, tarfile.open(fileobj=raw, mode="r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                member.name = Path(member.name).name  # flatten any leading folders
                tar.extract(member, out_dir, filter="data")
                print(f"  {member.name:45s} {member.size / 1e9:6.2f} GB  ({time.time() - start:5.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
