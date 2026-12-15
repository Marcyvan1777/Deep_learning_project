"""Render docs/report.md to the submitted PDF.

Markdown -> styled HTML -> Chrome headless -> PDF. Chrome rather than
LibreOffice because LibreOffice's HTML import collapses CSS tables, and
this report is mostly tables.

    python scripts/build_report.py

Needs `markdown` (pip) and Chrome. Writes SAM_vs_MedSAM_report.pdf at
the repository root.
"""
import io
import subprocess
import sys
from pathlib import Path

import markdown

PROJECT = Path(__file__).resolve().parent.parent
SRC = PROJECT / "docs" / "report.md"
PDF = PROJECT / "SAM_vs_MedSAM_report.pdf"
CHROME = [
    r"C:/Program Files/Google/Chrome/Application/chrome.exe",
    r"C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

CSS = """
@page { size: A4; margin: 2.0cm 2.2cm; }
body { font-family: "Cambria","Times New Roman",serif; font-size: 10.5pt;
       line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 19pt; line-height: 1.25; margin: 0 0 2pt 0; color:#111; }
h2 { font-size: 13.5pt; margin: 20pt 0 6pt 0; color:#111;
     border-bottom: 1px solid #c9c9c9; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt 0; color:#222; }
p { margin: 0 0 7pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 9pt 0 11pt 0;
        font-size: 9.3pt; break-inside: avoid; page-break-inside: avoid; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
th { background: #1F2937; color: #fff; text-align: left; padding: 4pt 6pt;
     font-family: Calibri, Arial, sans-serif; font-size: 8.6pt;
     letter-spacing: .3px; font-weight: bold; }
td { border-bottom: 1px solid #dcdcdc; padding: 3.5pt 6pt; vertical-align: top; }
tr:nth-child(even) td { background: #f6f7f8; }
code { font-family: "Courier New", monospace; font-size: 9pt;
       background: #f0f1f2; padding: 0 2px; }
ul, ol { margin: 0 0 8pt 0; padding-left: 16pt; }
li { margin-bottom: 3pt; text-align: justify; }
hr { border: none; border-top: 1px solid #c9c9c9; margin: 16pt 0; }
strong { color: #000; }
figure { margin: 12pt 0 14pt 0; break-inside: avoid; page-break-inside: avoid; }
figure img { width: 100%; height: auto; display: block;
             border: 1px solid #e3e3e3; }
figcaption { font-size: 8.8pt; color: #555; margin-top: 4pt;
             line-height: 1.35; text-align: left; }
figcaption strong { color: #111; }
blockquote { margin: 9pt 0; padding: 7pt 11pt; background: #f6f7f8;
             border-left: 3px solid #D97706; }
blockquote p { margin: 0; }
"""


def main():
    chrome = next((c for c in CHROME if Path(c).exists()), None)
    if chrome is None:
        sys.exit("Chrome not found; edit CHROME in this script.")
    body = markdown.markdown(io.open(SRC, encoding="utf-8").read(),
                             extensions=["tables", "attr_list", "sane_lists"])
    html = PROJECT / "docs" / "_report.html"
    io.open(html, "w", encoding="utf-8").write(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>SAM vs MedSAM - Project A report</title>"
        "<style>%s</style></head><body>%s</body></html>" % (CSS, body))
    if PDF.exists():
        PDF.unlink()
    subprocess.run([chrome, "--headless", "--disable-gpu",
                    "--no-pdf-header-footer",
                    "--print-to-pdf=%s" % PDF, html.as_uri()],
                   check=False, capture_output=True)
    html.unlink(missing_ok=True)
    if not PDF.exists():
        sys.exit("Chrome produced no PDF.")
    print("wrote %s (%.1f KB)" % (PDF, PDF.stat().st_size / 1024))


if __name__ == "__main__":
    main()
