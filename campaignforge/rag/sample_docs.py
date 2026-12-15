"""Writes three clearly FICTIONAL brand PDFs for development and demos."""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

NOTICE = "FICTIONAL SAMPLE DATA for software testing."

DOCS = {
    "brand_style_guide.pdf": [
        ["Brand colours: the primary colour is #0F172A and the accent colour is #3B82F6.",
         "The brand voice is clear, confident and practical."],
        ["Never use emojis on LinkedIn.",
         "YouTube videos must open with a 5-second hook.",
         "Instagram captions use at most 5 hashtags."],
    ],
    "product_fact_sheet.pdf": [
        ["Zentrova Flow is a workflow automation product for B2B operations teams.",
         "It connects to Slack and Google Sheets."],
        ["The Team plan costs 49 US dollars per user per month.",
         "The free trial lasts 14 days.",
         "Zentrova Flow does not offer an on-premise deployment."],
    ],
    "past_campaign_playbook.pdf": [
        ["Past lead-generation campaigns performed best with a single call to action.",
         "The preferred call to action is Book a demo."],
    ],
}


def write_samples(folder: Path) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    style = getSampleStyleSheet()["BodyText"]
    paths = []
    for filename, pages in DOCS.items():
        story = []
        for number, lines in enumerate(pages):
            if number:
                story.append(PageBreak())
            story += [Paragraph(line, style) for line in [NOTICE, *lines]]
        path = folder / filename
        SimpleDocTemplate(str(path), pagesize=A4).build(story)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in write_samples(Path(sys.argv[1] if len(sys.argv) > 1 else "data/brand_docs")):
        print("wrote", written)
