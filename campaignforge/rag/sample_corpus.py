"""A larger, clearly FICTIONAL brand corpus for testing RAG at scale, plus golden queries.

python -m campaignforge.rag.sample_corpus data/brand_corpus

Every document is invented test data about the fictional product "Zentrova Flow". The set is
built around edge cases: multi-page documents with running headers, footers and page
numbers; headings, bullets and Q&A; qualifiers ("Business plan only"); a footnote page; a
"Not included" section and a roadmap section inside a fact document; documents that must
never give claims (roadmap, competitor, internal draft); conflicting brand rules; an exact
duplicate; an oversized sentence; a long user guide; and unreadable PDFs (scanned, corrupt,
password-protected) that ingest must skip without failing the whole folder.
"""
from __future__ import annotations

import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from .sample_docs import write_samples

WRAP = 92  # characters per printed line, so paragraphs reach the PDF as wrapped lines

FORMATS = ", ".join(f"format {i} (.f{i})" for i in range(1, 95))
LONG_SENTENCE = f"Zentrova Flow can attach files in these formats: {FORMATS}."  # > 900 chars

GUIDE_TOPICS = ["approvals", "forms", "notifications", "reports", "permissions", "templates",
                "audit history", "comments", "deadlines", "escalations", "dashboards", "exports"]


def _guide_page(topic: str, n: int) -> list[str]:
    lines = [f"Working with {topic}"]
    for step in range(1, 7):
        lines.append(
            f"Step {step} for {topic}: open the {topic} panel, choose the workflow, and confirm "
            f"the change so that every team member sees the updated {topic} at once. This keeps "
            f"the {topic} process predictable for operations managers.")
    lines.append(f"Tip {n}: review your {topic} settings each quarter.")
    return lines


DOCS: dict[str, list[list[str]]] = {
    "product_documentation.pdf": [
        ["Overview",
         "Zentrova Flow routes approval requests between teams. Approval requests are sent to "
         "the approver by email and in Slack. Each workflow can have up to 25 steps.",
         "Teams of 5 to 500 people use it, e.g. finance, RevOps and HR teams in the U.S. and the EU."],
        ["Integrations",
         "• Connects to Slack channels",
         "• Exports data to Google Sheets",
         "• Imports contacts from HubSpot",
         "Integrations are set up by an administrator in a few clicks."],
        ["Security",
         "Data is encrypted at rest with AES-256.",
         "Single sign-on is available.",
         "Only the Business plan includes single sign-on.",
         "Audit history is kept for 12 months."],
        ["Performance",
         "Workflows sync every 15 minutes.*",
         LONG_SENTENCE,
         "* Sync times can be longer during scheduled maintenance."],
        ["Not included:",
         "• Salesforce sync",
         "• Microsoft Teams notifications",
         "Limitations",
         "Exports are limited to 10,000 rows per file."],
        ["Roadmap",
         "A mobile app is planned for next year.",
         "Salesforce sync is planned for next year."],
    ],
    "product_faq.pdf": [
        ["Frequently asked questions",
         "Q: How long is the free trial?",
         "A: The free trial lasts 14 days.",
         "Q: Is there a mobile app?",
         "A: Zentrova Flow does not have a mobile app."],
        ["Q: Where is data hosted?",
         "A: Data is hosted in the EU and the US.",
         "Q: Can I cancel at any time?",
         "A: Monthly plans can be cancelled at any time."],
        ["Q: Do you offer phone support?",
         "A: Phone support is not offered.",
         "Q: Is there an API?",
         "A: Zentrova Flow has a REST API for workflow data."],
    ],
    "pricing_sheet.pdf": [
        ["Plans",
         "The Team plan costs 49 US dollars per user per month.",
         "The Business plan costs 99 US dollars per user per month.",
         "Annual billing gives a 10 percent discount."],
        ["Billing",
         "Invoices are issued on the first day of each month.",
         "Payments are accepted by card and bank transfer."],
    ],
    "product_user_guide.pdf": [_guide_page(t, i) for i, t in enumerate(GUIDE_TOPICS, 1)],
    "product_roadmap.pdf": [
        ["Roadmap 2027",
         "A mobile app for iOS and Android is planned for the third quarter.",
         "Salesforce sync is coming next year.",
         "Zentrova Flow will cut approval time in half."],
    ],
    "competitor_comparison.pdf": [
        ["Comparison",
         "Rivalo offers a mobile app and Salesforce sync.",
         "Zentrova Flow is cheaper than Rivalo for teams of 50 people."],
    ],
    "internal_draft_messaging.pdf": [
        ["Draft messaging",
         "Zentrova Flow cuts operating costs by 50 percent.",
         "Zentrova Flow is SOC 2 certified."],
    ],
    "brand_guidelines_linkedin.pdf": [
        ["LinkedIn guidelines",
         "LinkedIn posts use at most 3 hashtags.",
         "The LinkedIn tone is executive and concise.",
         "Never use emojis on LinkedIn."],
    ],
    "brand_typography.pdf": [
        ["Typography",
         "Headlines use the Inter typeface in bold.",
         "Body text uses Inter at 16 pixels."],
    ],
    "campaign_playbook_q2.pdf": [
        ["Q2 results",
         "Q2 webinars generated 120 demo requests.",
         "Carousel posts outperformed single images on Instagram.",
         "The preferred call to action is Request a demo."],
    ],
}

HEADER = {name: f"Zentrova Flow {name[:-4].replace('_', ' ').title()} - fictional test data"
          for name in DOCS}


def _draw(path: Path, pages: list[list[str]], header: str) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    total = len(pages)
    for number, lines in enumerate(pages, start=1):
        y = 810
        c.drawString(40, y, header)
        y -= 24
        for line in lines:
            indent = "  " if line.startswith("•") else ""
            for piece in textwrap.wrap(line, WRAP, subsequent_indent=indent) or [""]:
                if y < 60:
                    raise ValueError(f"{path.name} page {number} overflows; shorten it")
                c.drawString(40, y, piece)
                y -= 13
            y -= 4
        c.drawString(40, 30, f"Page {number} of {total}")
        c.showPage()
    c.save()


def write_corpus(folder: Path) -> dict[str, Path]:
    """Write the three original samples plus the larger set. Returns name -> path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {p.name: p for p in write_samples(folder)}
    for name, pages in DOCS.items():
        _draw(folder / name, pages, HEADER[name])
        paths[name] = folder / name
    # exact duplicate of a fact sheet (search must not show the same text twice)
    dup = folder / "product_fact_sheet_copy.pdf"
    dup.write_bytes((folder / "product_fact_sheet.pdf").read_bytes())
    paths[dup.name] = dup
    # unreadable inputs: ingest must skip them and say why
    blank = PdfWriter()
    blank.add_blank_page(595, 842)
    blank.add_blank_page(595, 842)
    blank.write(folder / "scanned_brochure.pdf")
    (folder / "corrupt_upload.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    locked = PdfWriter()
    for page in PdfReader(str(folder / "pricing_sheet.pdf")).pages:
        locked.add_page(page)
    locked.encrypt("secret", algorithm="AES-128")
    locked.write(folder / "locked_pricing.pdf")
    for name in ("scanned_brochure.pdf", "corrupt_upload.pdf", "locked_pricing.pdf"):
        paths[name] = folder / name
    return paths


UNREADABLE = ("corrupt_upload.pdf", "locked_pricing.pdf", "scanned_brochure.pdf")


@dataclass(frozen=True)
class GoldenQuery:
    query: str
    purpose: str  # "facts" (product documents) or "guidance" (brand + playbook documents)
    expected: tuple[str, ...]  # any of these citations counts as a hit


GOLDEN: tuple[GoldenQuery, ...] = (
    GoldenQuery("How long is the free trial?", "facts",
                ("[Product Faq, Page 1]", "[Product Fact Sheet, Page 2]", "[Product Fact Sheet Copy, Page 2]")),
    GoldenQuery("Which tools does it integrate with?", "facts",
                ("[Product Documentation, Page 2]", "[Product Fact Sheet, Page 1]", "[Product Fact Sheet Copy, Page 1]")),
    GoldenQuery("Is customer data encrypted?", "facts", ("[Product Documentation, Page 3]",)),
    GoldenQuery("What does the Business plan cost per user?", "facts", ("[Pricing Sheet, Page 1]",)),
    GoldenQuery("Is there a discount for paying yearly?", "facts", ("[Pricing Sheet, Page 1]",)),
    GoldenQuery("Does it support Salesforce?", "facts", ("[Product Documentation, Page 5]",)),
    GoldenQuery("Is there a mobile app?", "facts", ("[Product Faq, Page 1]",)),
    GoldenQuery("How often do workflows sync?", "facts", ("[Product Documentation, Page 4]",)),
    GoldenQuery("Where is customer data stored?", "facts", ("[Product Faq, Page 2]",)),
    GoldenQuery("How do I set up escalations?", "facts", ("[Product User Guide, Page 10]",)),
    GoldenQuery("How many hashtags can a LinkedIn post use?", "guidance", ("[Brand Guidelines Linkedin, Page 1]",)),
    GoldenQuery("What is the brand accent colour?", "guidance", ("[Brand Style Guide, Page 1]",)),
    GoldenQuery("Which typeface do headlines use?", "guidance", ("[Brand Typography, Page 1]",)),
    GoldenQuery("What worked on Instagram in past campaigns?", "guidance", ("[Campaign Playbook Q2, Page 1]",)),
    GoldenQuery("How should YouTube videos open?", "guidance", ("[Brand Style Guide, Page 2]",)),
)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/brand_corpus")
    for written in write_corpus(target).values():
        print("wrote", written)
