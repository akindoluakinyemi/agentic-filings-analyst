from decimal import Decimal

import pytest

from filings_agent.ingest.chunk import chunk_blocks, chunk_tables, count_tokens
from filings_agent.ingest.models import TextBlock
from filings_agent.ingest.numbers import parse_number
from filings_agent.ingest.parse import doc_meta_from_path, parse_pdf


@pytest.fixture(scope="module")
def parsed(sample_pdf):
    return parse_pdf(sample_pdf)


# --- metadata -------------------------------------------------------------

def test_metadata_from_filename(parsed):
    assert parsed.meta.doc_id == "acme_2024"
    assert parsed.meta.company == "acme"
    assert parsed.meta.fiscal_year == 2024
    assert parsed.meta.page_count >= 5


def test_bad_filename_is_rejected(tmp_path):
    bad = tmp_path / "Annual Report FINAL.pdf"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="rename"):
        doc_meta_from_path(bad, 1)


# --- parsing --------------------------------------------------------------

def test_headings_become_sections(parsed):
    sections = {b.section for b in parsed.blocks}
    assert {"Chair's statement", "Financial review", "Principal risks"} <= sections


def test_running_footer_removed(parsed):
    text = " ".join(b.text for b in parsed.blocks)
    assert "Annual Report 2024" not in text
    assert "Page 3" not in text


def test_table_extracted_with_title_and_page(parsed):
    assert len(parsed.tables) == 1
    t = parsed.tables[0]
    assert t.page == 2
    assert t.title == "Group income statement"
    assert t.header == ["€m", "2024", "2023"]
    assert t.rows[0] == ["Revenue", "13,444.0", "10,775.2"]


def test_table_numbers_not_duplicated_in_body_text(parsed):
    text = " ".join(b.text for b in parsed.blocks)
    assert "11,451.3" not in text


def test_pages_are_one_based(parsed):
    chair = next(b for b in parsed.blocks if b.section == "Chair's statement")
    assert chair.page == 1


# --- chunking -------------------------------------------------------------

def test_chunks_respect_size_and_sections(parsed):
    chunks = chunk_blocks(parsed.meta, parsed.blocks, max_tokens=200, overlap_tokens=40)
    assert all(c.token_count <= 200 for c in chunks)
    for c in chunks:  # every block in a chunk shares its section
        assert c.section is not None
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_overlap_carries_context():
    from filings_agent.ingest.models import DocMeta

    meta = DocMeta("x_2024", "x", 2024, "x_2024.pdf", 1, "0")
    blocks = [TextBlock(1, f"Paragraph {i}. " + "word " * 30, "S") for i in range(6)]
    chunks = chunk_blocks(meta, blocks, max_tokens=100, overlap_tokens=50)
    assert len(chunks) > 1
    # the last paragraph of chunk n starts chunk n+1
    last_par = chunks[0].content.split("\n\n")[-1]
    assert chunks[1].content.startswith(last_par)


def test_long_paragraph_is_split():
    from filings_agent.ingest.models import DocMeta

    meta = DocMeta("x_2024", "x", 2024, "x_2024.pdf", 1, "0")
    long = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_blocks(meta, [TextBlock(1, long, "S")], max_tokens=120, overlap_tokens=0)
    assert len(chunks) > 1
    assert all(count_tokens(c.content) <= 120 for c in chunks)


def test_table_chunk_is_markdown(parsed):
    [chunk] = chunk_tables(parsed.meta, parsed.tables)
    assert chunk.content.startswith("Table: Group income statement")
    assert "| Revenue | 13,444.0 | 10,775.2 |" in chunk.content


# --- numbers --------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("13,444.0", Decimal("13444.0")),
        ("(11,451.3)", Decimal("-11451.3")),
        ("€1,234", Decimal(1234)),
        ("12.5%", Decimal("12.5")),
        ("—", None),
        ("", None),
        ("n/a", None),
        ("Revenue", None),
        ("2,016m", Decimal(2016)),
        ("97 28", None),            # two values fused by the table detector
        ("166 (91%)", None),
        ("12,34", None),
    ],
)
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


@pytest.mark.parametrize(
    "raw,value,unit",
    [
        ("100 %", Decimal(100), "%"),
        ("(7)%", Decimal(-7), "%"),
        ("(51)%", Decimal(-51), "%"),
        ("169m", Decimal(169), "m"),
        ("1.2bn", Decimal("1.2"), "bn"),
        ("(1,234.5)", Decimal("-1234.5"), None),
    ],
)
def test_parse_cell_units(raw, value, unit):
    from filings_agent.ingest.numbers import parse_cell

    assert parse_cell(raw) == (value, unit)
