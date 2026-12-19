"""Render DEMO_GUIDE.md (with its screenshots) to DEMO_GUIDE.pdf using the local Chrome.

    python -m scripts.build_guide_pdf
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "DEMO_GUIDE.md"
OUT = ROOT / "DEMO_GUIDE.pdf"

CSS = """
@page { size: A4; margin: 14mm 13mm 16mm; }
* { box-sizing: border-box; }
body { font: 10.4pt/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; color: #161a2b; }
h1 { font-size: 21pt; margin: 0 0 6pt; letter-spacing: -.02em; color: #12152a; }
h2 { font-size: 14.5pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 2px solid #4f46e5; color: #12152a; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; color: #4f46e5; break-after: avoid; }
p, li { margin: 3pt 0; }
ul, ol { padding-left: 16pt; margin: 4pt 0; }
code { font: 9pt ui-monospace, Menlo, monospace; background: #f0f1f6; padding: 0 3pt; border-radius: 3pt; }
blockquote { margin: 8pt 0; padding: 7pt 11pt; background: #eef0ff; border-left: 3pt solid #4f46e5; border-radius: 4pt; }
blockquote p { margin: 0; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 8pt; font-size: 9.4pt; break-inside: auto; }
th { text-align: left; background: #f3f4fa; color: #4a5068; font-weight: 650; padding: 4pt 6pt; border-bottom: 1px solid #d9dce8; }
td { padding: 4pt 6pt; border-bottom: 1px solid #eceef5; vertical-align: top; }
tr { break-inside: avoid; }
img { display: block; max-width: 100%; max-height: 236mm; margin: 6pt auto 4pt; border: 1px solid #d9dce8; border-radius: 5pt; break-inside: avoid; }
p:has(> img) { break-inside: avoid; }
hr { border: 0; border-top: 1px solid #e3e6ef; margin: 12pt 0; }
strong { color: #12152a; }
em { color: #4a5068; }
"""


def main() -> None:
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    html_body = md.render(SRC.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # downscale screenshots to JPEG so the PDF stays small
        def swap(m: re.Match) -> str:
            src = ROOT / m.group(1)
            dst = tmp / (src.stem + ".jpg")
            im = Image.open(src).convert("RGB")
            if im.width > 1700:
                im = im.resize((1700, round(im.height * 1700 / im.width)), Image.LANCZOS)
            im.save(dst, "JPEG", quality=86, optimize=True)
            return f'src="{dst.as_uri()}"'
        html_body = re.sub(r'src="([^"]+\.png)"', swap, html_body)
        page_html = tmp / "guide.html"
        page_html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                             f"<body>{html_body}</body></html>")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.goto(page_html.as_uri())
            page.wait_for_load_state("networkidle")
            page.pdf(path=str(OUT), format="A4", print_background=True, display_header_footer=True,
                     header_template="<span></span>",
                     footer_template="<div style='font-size:8px;color:#8a90a6;width:100%;text-align:center'>"
                                     "Multimodal GraphRAG: demo guide · <span class='pageNumber'></span>/<span class='totalPages'></span></div>",
                     margin={"top": "14mm", "bottom": "16mm", "left": "13mm", "right": "13mm"})
            browser.close()
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
