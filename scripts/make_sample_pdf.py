"""Generate the synthetic sample PDF manual (page-numbered citations demo).

Run:  python scripts/make_sample_pdf.py
Requires: reportlab (dev dependency). The generated PDF is committed to
data/sample_docs/ so end users never need to run this.
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_docs" / "workplace_safety_manual.pdf"

PAGES = [
    (
        "Workplace Safety Manual",
        [
            "Synthetic sample document created for this portfolio project. "
            "The company Northwind Labs and every rule below are fictional.",
            "This manual explains how employees keep the office safe. Every "
            "employee must complete the workplace safety training within 14 "
            "days of joining and refresh it once every year. Safety wardens "
            "are appointed for each floor and wear orange vests during drills.",
            "Report hazards such as damaged cables, blocked exits or water "
            "leaks to the facilities team through the help desk portal. "
            "Urgent hazards must also be reported by phone to the facilities "
            "hotline. The facilities team acknowledges hazard reports within "
            "4 working hours.",
        ],
    ),
    (
        "Fire Safety and Evacuation",
        [
            "Fire drills are held once every quarter and participation is "
            "mandatory for everyone in the building. When the alarm sounds, "
            "employees leave by the nearest staircase and must never use "
            "the elevators during an evacuation.",
            "The assembly point is the north parking area, where safety "
            "wardens take attendance within 10 minutes of evacuation. "
            "Employees must not re-enter the building until the fire "
            "officer gives the all-clear signal.",
            "Fire extinguishers are inspected every 6 months and are "
            "located beside every staircase door. Only trained wardens "
            "should attempt to use an extinguisher, and only on a fire "
            "smaller than a waste bin.",
        ],
    ),
    (
        "Ergonomics and Visitor Access",
        [
            "Employees receive an ergonomic assessment within 30 days of "
            "joining. Sit-stand desks are standard on all floors, and "
            "employees should take a 5 minute movement break every hour.",
            "Visitors must register at reception and wear a visitor badge "
            "at all times. A host employee must escort visitors in "
            "restricted areas such as server rooms. Visitor badges expire "
            "automatically at the end of the day.",
            "Contractors working on site for more than 5 days complete the "
            "same safety induction as employees. The facilities team "
            "reviews this manual every 12 months.",
        ],
    ),
]


def main() -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        title="Workplace Safety Manual",
        author="Northwind Labs (synthetic sample)",
        leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
    )
    story = []
    for i, (heading, paragraphs) in enumerate(PAGES):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["Title"] if i == 0 else styles["Heading1"]))
        story.append(Spacer(1, 6 * mm))
        for para in paragraphs:
            story.append(Paragraph(para, styles["BodyText"]))
            story.append(Spacer(1, 4 * mm))
    doc.build(story)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
