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
/* Single-column preprint layout, in the manner of an arXiv article:
   Times body, booktabs rules (no vertical lines, no fills), captions
   below figures and above tables. */
@page { size: A4; margin: 2.4cm 2.5cm; }
body { font-family: "Nimbus Roman","Times New Roman",Times,serif;
       font-size: 10.5pt; line-height: 1.42; color: #000; }

.titleblock { text-align: center; margin: 0 0 16pt 0; }
.titleblock p { text-align: center; }
.titleblock h1 { font-size: 17.5pt; font-weight: bold; line-height: 1.22;
                 margin: 0 0 4pt 0; }
.titleblock .sub { font-size: 12.5pt; margin: 0 0 12pt 0; }
.titleblock .authors { font-size: 11pt; margin: 0 0 2pt 0; }
.titleblock .affil { font-size: 9.6pt; font-style: italic; color: #222;
                     margin: 0 0 1pt 0; }
.titleblock .meta { font-size: 9.2pt; color: #333; margin: 6pt 0 0 0; }
.titleblock .meta code { font-size: 8.8pt; }

.abstract { margin: 0 auto 14pt auto; width: 86%; }
.abstract h3 { text-align: center; font-size: 11pt; font-weight: bold;
               margin: 0 0 5pt 0; }
.abstract p { font-size: 9.7pt; line-height: 1.38; text-align: justify;
              margin: 0 0 5pt 0; }

h2 { font-size: 12.5pt; font-weight: bold; margin: 17pt 0 6pt 0; }
h3 { font-size: 11pt; font-weight: bold; margin: 12pt 0 4pt 0; }
h2 + p, h3 + p { margin-top: 0; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; hyphens: auto; }

table { border-collapse: collapse; margin: 3pt auto 11pt auto;
        font-size: 9pt; break-inside: avoid; page-break-inside: avoid;
        border-top: 1.1pt solid #000; border-bottom: 1.1pt solid #000; }
thead th { background: none; color: #000; font-weight: bold;
           text-align: left; padding: 3.5pt 9pt;
           border-bottom: 0.6pt solid #000; }
td { border: none; padding: 2.8pt 9pt; vertical-align: top; }
.tabcap { font-size: 8.9pt; text-align: center; margin: 11pt 0 0 0; }

figure { margin: 11pt 0 12pt 0; break-inside: avoid;
         page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
figcaption { font-size: 8.9pt; color: #000; margin-top: 5pt;
             line-height: 1.33; text-align: justify; }

code { font-family: "Nimbus Mono PS","Courier New",monospace;
       font-size: 8.9pt; }
pre { background: #f4f4f4; padding: 6pt 8pt; font-size: 8.8pt;
      border-left: 2pt solid #999; overflow-x: hidden; }
ul, ol { margin: 0 0 7pt 0; padding-left: 15pt; }
li { margin-bottom: 2.5pt; text-align: justify; }
hr { border: none; border-top: 0.5pt solid #999; margin: 14pt 0; }
.url { text-align: left; font-size: 9.2pt; margin: 2pt 0 8pt 0;
       overflow-wrap: anywhere; }
a { color: #1a4fa0; text-decoration: none; }
a:hover { text-decoration: underline; }
.refs p { font-size: 9.3pt; text-indent: -14pt; padding-left: 14pt;
          margin: 0 0 3pt 0; text-align: left; }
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
