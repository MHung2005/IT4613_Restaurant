"""Create the submission archive: source code, docs, served model artifacts and the minimal data the web needs.

Raw Yelp files, intermediate databases, caches, virtualenvs and node_modules are excluded.

Usage: python scripts/package_submission.py [output.zip]
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["recsys", "backend", "frontend/src", "scripts", "tests", "docs", "experiments/results",
                "artifacts/serving"]
INCLUDE_FILES = ["README.md", "pyproject.toml", "uv.lock", "Makefile", "Dockerfile", ".dockerignore", ".gitignore",
                 "frontend/package.json",
                 "frontend/package-lock.json", "frontend/index.html", "frontend/vite.config.ts",
                 "frontend/tsconfig.json", "frontend/tailwind.config.js", "frontend/postcss.config.js",
                 "data/processed/restaurants.parquet", "data/processed/users.parquet",
                 "data/processed/interactions.parquet", "data/processed/item_context.parquet"]
SKIP = {"__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", ".locks"}


def main(out: Path) -> None:
    files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts)]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(set(files)):
            z.write(f, Path("sourcecode") / f.relative_to(ROOT))
    print(f"{out}: {len(set(files))} files, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "sourcecode_submission.zip")
