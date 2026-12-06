"""Build report/report.pdf from report/report.md (needs markdown-it-py and Chrome or Chromium)."""

import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #1d1d1f; }
h1 { font-size: 20pt; margin: 0 0 4pt; }
h2 { font-size: 14pt; margin-top: 18pt; border-bottom: 1px solid #ccc; padding-bottom: 3pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 12pt; break-after: avoid; }
table { border-collapse: collapse; margin: 6pt 0 10pt; width: 100%; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt 8pt; font-size: 8pt; line-height: 1.3; overflow-x: hidden; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 3px solid #c0392b; margin: 8pt 0; padding: 2pt 10pt; color: #444; background: #fbf3f2; }
hr { display: none; }
"""


def main() -> None:
    body = MarkdownIt("commonmark").enable("table").render((HERE / "report.md").read_text(encoding="utf-8"))
    html = HERE / "report.html"
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    browser = next((shutil.which(b) for b in ("google-chrome", "chromium", "chromium-browser") if shutil.which(b)), None)
    if browser is None:
        sys.exit("Chrome or Chromium is required to print the PDF; report.html was written.")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE / 'report.pdf'}", html.as_uri()], check=True, capture_output=True)
    html.unlink()
    print(f"wrote {HERE / 'report.pdf'}")


if __name__ == "__main__":
    main()
