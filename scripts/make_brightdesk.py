"""Write the fictional second company, BrightDesk: three PDFs and a logo.

    .venv\\Scripts\\python scripts\\make_brightdesk.py      writes data\\sample_companies\\brightdesk\\

Everything is invented. BrightDesk differs from the first sample company on purpose (product
category, colours, price, trial, hashtag limit, call to action, banned word), so a live run of both
shows whether anything crosses over. No network, no key. The same input gives the same bytes.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campaignforge.rag.sample_docs import NOTICE   # noqa: E402  "FICTIONAL SAMPLE DATA ..." on every page
from campaignforge.tools.banner import hex_to_rgb, load_font   # noqa: E402

OUT = ROOT / "data" / "sample_companies" / "brightdesk"
PRIMARY, ACCENT = "#14532D", "#F59E0B"
BANNED_WORD = "cubicle"
DOCS = {
    "brightdesk_fact_sheet.pdf": [
        ["BrightDesk is a desk booking product for hybrid offices.",
         "Employees reserve a desk or a meeting room from a floor map."],
        ["The Studio plan costs 6 US dollars per desk per month.",
         "The free trial lasts 30 days.",
         "BrightDesk does not offer visitor badge printing."],
    ],
    "brightdesk_style_guide.pdf": [
        [f"Brand colours: the primary colour is {PRIMARY} and the accent colour is {ACCENT}.",
         "The brand voice is friendly, plain and direct."],
        [f"Never use the word '{BANNED_WORD}'.",
         "Instagram captions use at most 3 hashtags."],
    ],
    "brightdesk_playbook.pdf": [
        ["Past campaigns for office managers performed best when they opened with one short question.",
         "The preferred call to action is Book a call."],
    ],
}


def write_pdfs(folder: Path) -> list[Path]:
    style = getSampleStyleSheet()["BodyText"]
    paths = []
    for name, pages in DOCS.items():
        story = []
        for number, lines in enumerate(pages):
            story += [PageBreak()] if number else []
            story += [Paragraph(line, style) for line in [NOTICE, *lines]]
        paths.append(folder / name)
        SimpleDocTemplate(str(paths[-1]), pagesize=A4, invariant=1, title=f"{NOTICE} {name}").build(story)
    return paths


def draw_logo() -> Image.Image:
    """An invented mark: an amber sun over a desk line, and the name, on a green panel."""
    image = Image.new("RGBA", (640, 160), (0, 0, 0, 0))
    canvas = ImageDraw.Draw(image)
    amber = hex_to_rgb(ACCENT) + (255,)
    canvas.rounded_rectangle((0, 0, 639, 159), radius=36, fill=hex_to_rgb(PRIMARY) + (255,))
    canvas.pieslice((40, 42, 124, 126), 180, 360, fill=amber)
    canvas.rounded_rectangle((28, 94, 136, 106), radius=6, fill=amber)
    font = load_font(80)
    box = canvas.textbbox((0, 0), "BrightDesk", font=font)
    canvas.text((164 - box[0], (160 - (box[3] - box[1])) // 2 - box[1]), "BrightDesk", font=font, fill=(255,) * 4)
    return image


def main(folder: Path = OUT) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    paths = write_pdfs(folder)
    draw_logo().save(folder / "logo.png", format="PNG", optimize=True)
    for path in (*paths, folder / "logo.png"):
        print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
