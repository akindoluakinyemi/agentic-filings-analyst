"""Builds a small synthetic annual report so tests don't need real PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FILLER = (
    "Our operating performance this year reflected disciplined cost control and "
    "strong demand across our core markets. Management continued to invest in the "
    "fleet while maintaining a conservative balance sheet. "
)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawString(40, 20, "Acme Airways plc  Annual Report 2024")
    canvas.drawRightString(555, 20, f"Page {doc.page}")
    canvas.restoreState()


def build_sample_report(path: Path) -> Path:
    styles = getSampleStyleSheet()
    h, body = styles["Heading1"], styles["BodyText"]
    story = [
        Paragraph("Chair's statement", h),
        Paragraph(FILLER * 4, body),
        Paragraph("Fuel prices fell during the second half of the year.", body),
        PageBreak(),
        Paragraph("Financial review", h),
        Paragraph(
            "Revenue increased to €13,444m. Net debt reduced to €1,234.5m at year end.",
            body,
        ),
        Spacer(1, 12),
        Paragraph("Group income statement", styles["Heading3"]),
    ]
    table = Table(
        [
            ["€m", "2024", "2023"],
            ["Revenue", "13,444.0", "10,775.2"],
            ["Operating costs", "(11,451.3)", "(9,327.1)"],
            ["Profit after tax", "1,917.0", "1,313.6"],
            ["Exceptional items", "—", "(12.0)"],
        ]
    )
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    story += [table, PageBreak(), Paragraph("Principal risks", h)]
    for _ in range(4):
        story += [Paragraph(FILLER * 6, body), PageBreak()]

    SimpleDocTemplate(str(path), pagesize=A4).build(
        story, onFirstPage=_footer, onLaterPages=_footer
    )
    return path


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> Path:
    return build_sample_report(tmp_path_factory.mktemp("raw") / "acme_2024.pdf")
