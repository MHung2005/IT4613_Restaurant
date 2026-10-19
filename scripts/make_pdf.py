"""Render a Markdown document (with images) to PDF through a headless Chromium browser.

Usage: python scripts/make_pdf.py docs/BAO_CAO.md docs/BAO_CAO.pdf
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Be Vietnam Pro', 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.55;
       color: #1B2333; }
h1 { font-size: 20pt; margin: 0 0 4pt; color: #163A75; }
h2 { font-size: 14.5pt; margin-top: 18pt; border-bottom: 2px solid #1B2333; padding-bottom: 2pt; }
h3 { font-size: 12pt; margin-top: 12pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.8pt; width: 100%; }
th, td { border-bottom: 1px solid #E3E6EC; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #1B2333; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #F1F3F7; padding: 0 2pt; }
pre { background: #F1F3F7; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
img { max-width: 100%; display: block; margin: 6pt auto; page-break-inside: avoid; }
blockquote { color: #5E6678; border-left: 3px solid #E3A612; margin-left: 0; padding-left: 8pt; }
tr, img { page-break-inside: avoid; }
"""


def browser() -> str:
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    for name in ("chromium", "chromium-browser", "google-chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    raise SystemExit("No Chromium-based browser found")


def main(src: Path, dst: Path) -> None:
    html = markdown.markdown(src.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    page = src.with_suffix(".print.html")
    page.write_text(f"<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
                    f"<link href='https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;600;700"
                    f"&display=swap' rel='stylesheet'><style>{CSS}</style></head><body>{html}</body></html>",
                    encoding="utf-8")
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={dst.resolve()}", page.resolve().as_uri()], check=True, timeout=180)
    page.unlink()
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
