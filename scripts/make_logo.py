"""Draw the brand's plain wordmark for the banner watermark, from the brand documents only.

    .venv\\Scripts\\python scripts\\make_logo.py            writes data\\brand\\logo.png

The Brand Style Guide gives colours but says nothing about a logo, so this is NOT a designed
logo: it is the product name, as the Product Fact Sheet writes it, in the style guide's accent
colour on a rounded panel in its primary colour. Nothing else is invented (no symbol, no
tagline, no other colour); the transparent corners are the only other pixels. No network, no
key. Prints where the name and each colour came from. Exit codes: 0 written, 2 a document does
not state what is needed.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campaignforge.tools.banner import hex_to_rgb, load_font   # noqa: E402  the banners' own font

DOCS = ROOT / "data" / "brand_docs"
STYLE_GUIDE = DOCS / "brand_style_guide.pdf"
FACT_SHEET = DOCS / "product_fact_sheet.pdf"
OUT = ROOT / "data" / "brand" / "logo.png"
SIZE = (640, 160)                    # wide and short: the banner shrinks it to 16% x 12%
COLOUR = re.compile(r"\b(primary|accent) colou?r is (#[0-9A-Fa-f]{6})\b")
NAME = re.compile(r"^((?:[A-Z][\w-]*\s){0,3}[A-Z][\w-]*) is an? ", re.MULTILINE)


def pages(path: Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(path).pages]


def find(path: Path, pattern: re.Pattern[str]) -> list[tuple[int, re.Match[str]]]:
    return [(number, m) for number, text in enumerate(pages(path), start=1) for m in pattern.finditer(text)]


def brand_facts() -> dict[str, tuple[str, str]]:
    """{"name"|"primary"|"accent": (value, "Doc, Page N")}; a missing one is left out."""
    found: dict[str, tuple[str, str]] = {}
    for number, m in find(FACT_SHEET, NAME)[:1]:
        found["name"] = (m.group(1), f"Product Fact Sheet, Page {number}")
    for number, m in find(STYLE_GUIDE, COLOUR):
        found.setdefault(m.group(1).lower(), (m.group(2).upper(), f"Brand Style Guide, Page {number}"))
    return found


def draw(name: str, primary: str, accent: str) -> Image.Image:
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    canvas = ImageDraw.Draw(image)
    width, height = SIZE
    canvas.rounded_rectangle((0, 0, width - 1, height - 1), radius=height // 4, fill=hex_to_rgb(primary) + (255,))
    pad = height // 4
    size = height
    while size > 12:                 # largest font that fits inside the panel
        font = load_font(size)
        box = canvas.textbbox((0, 0), name, font=font)
        if box[2] - box[0] <= width - 2 * pad and box[3] - box[1] <= height - 2 * pad:
            break
        size -= 2
    x = (width - (box[2] - box[0])) // 2 - box[0]
    y = (height - (box[3] - box[1])) // 2 - box[1]
    canvas.text((x, y), name, font=font, fill=hex_to_rgb(accent) + (255,))
    return image


def main() -> int:
    facts = brand_facts()
    missing = [k for k in ("name", "primary", "accent") if k not in facts]
    if missing:
        print(f"The brand documents do not state: {', '.join(missing)}. Nothing written.")
        return 2
    for key in ("name", "primary", "accent"):
        print(f"{key:8} {facts[key][0]:15} from [{facts[key][1]}]")
    print("logo     the Brand Style Guide says nothing about a logo: plain wordmark only")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    draw(facts["name"][0], facts["primary"][0], facts["accent"][0]).save(OUT, format="PNG", optimize=True)
    print(f"wrote    {OUT.relative_to(ROOT)} ({SIZE[0]}x{SIZE[1]} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
