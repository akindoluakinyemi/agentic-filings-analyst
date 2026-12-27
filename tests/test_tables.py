"""Regression tests built from real tables in Ryanair's FY2024 annual report.

Each fixture is the raw cell text the PDF table detector produced, copied
verbatim, so these tests pin the exact failure modes seen on real filings.
"""

from filings_agent.ingest.tables import normalise

# p.222: four header rows, spanning caption, units row.
REVENUE_BY_COUNTRY = [
    ["", "", "Year ended", ""],
    ["", "", "March 31,", ""],
    ["", "2024", "2023", "2022"],
    ["", "€M", "€M", "€M"],
    ["Italy", "2,853.3", "2,364.5", "1,188.8"],
    ["Total revenue", "13,443.8", "10,775.2", "4,800.9"],
]

# p.69: detector fused the 2022 and 2021 columns.
OTHER_DATA = [
    ["", "", "Fiscal Year ended March 31,", None, ""],
    ["Other Data:", "2024", "2023", "2022 2021", "2020"],
    ["Revenue Passengers Booked (millions)", "184", "169", "97 28", "149"],
    ["Booked Passenger Load Factor", "94%", "93%", "82% 71%", "95%"],
    ["Sectors Flown", "1,022,455", "946,643", "620,524 204,828", "823,897"],
]

# p.69: negative percentages inside a fused column.
OPERATING_DATA = [
    ["", "", "Fiscal Year ended March 31,", None, ""],
    ["Operating Data:", "2024", "2023", "2022 2021", "2020"],
    ["Operating Margin", "15%", "13%", "(7)% (51)%", "13%"],
]

# p.119: percentage table; header has years but no unit row.
COST_MIX = [
    ["", "Fiscal Year ended March 31,", None, ""],
    ["", "2024", "2023", "2022"],
    ["Total revenues", "100 %", "100 %", "100 %"],
    ["Operating profit/(loss)", "15", "13", "(7)"],
]

# p.30: text-only governance table.
ATTENDANCE = [
    ["Name", "Board", "Audit", "Nomco"],
    ["Mr. S. McCarthy (Chair)", "8/8", "", "5/5"],
]


def test_multi_row_header_gives_periods_and_units():
    t = normalise(REVENUE_BY_COUNTRY)
    assert t.periods == [None, 2024, 2023, 2022]
    assert t.units == [None, "€M", "€M", "€M"]
    assert t.rows[-1] == ["Total revenue", "13,443.8", "10,775.2", "4,800.9"]
    assert len(t.rows) == 2  # header rows are not data


def test_spanning_caption_is_not_glued_to_one_column():
    t = normalise(COST_MIX)
    assert t.caption == "Fiscal Year ended March 31,"
    assert t.header == ["", "2024", "2023", "2022"]


def test_fused_columns_are_split():
    t = normalise(OTHER_DATA)
    assert t.periods == [None, 2024, 2023, 2022, 2021, 2020]
    assert t.rows[0] == ["Revenue Passengers Booked (millions)", "184", "169", "97", "28", "149"]
    assert t.rows[1][3:5] == ["82%", "71%"]
    assert t.rows[2][3:5] == ["620,524", "204,828"]


def test_fused_negative_percentages_are_split():
    t = normalise(OPERATING_DATA)
    assert t.rows[0] == ["Operating Margin", "15%", "13%", "(7)%", "(51)%", "13%"]


def test_unsplittable_cell_is_kept_whole_not_guessed():
    rows = [["", "2022 2021"], ["Odd row", "1 2 3"]]
    t = normalise(rows)
    assert t.rows[0] == ["Odd row", "1 2 3", ""]  # parse_cell rejects it later


def test_text_table_keeps_first_row_as_header():
    t = normalise(ATTENDANCE)
    assert t.header == ["Name", "Board", "Audit", "Nomco"]
    assert t.periods == [None, None, None, None]
    assert len(t.rows) == 1


# p.191: columns are asset classes; the year is in the row-label header cell.
PPE = [
    ["Year ended March 31, 2024 Cost", "Aircraft", "Hangar and Buildings", "Total"],
    ["", "€M", "€M", "€M"],
    ["At March 31, 2023", "15,124.8", "155.3", "15,525.8"],
]


def test_single_table_year_applies_to_category_columns():
    t = normalise(PPE)
    assert t.periods == [None, 2024, 2024, 2024]
    assert t.units == [None, "€M", "€M", "€M"]


def test_table_with_no_year_has_no_period():
    t = normalise([["Location", "Site Area"], ["Dublin Airport", "8,190"]])
    assert t.periods == [None, None]


def test_row_date_beats_table_year_but_not_year_column():
    from filings_agent.ingest.tables import cell_period

    assert cell_period(2024, True, "At March 31, 2023") == 2023    # PPE opening balance
    assert cell_period(None, False, "Balance at March 31, 2021") == 2021
    assert cell_period(2024, False, "Debt maturing 2030") == 2024  # real year column wins
    assert cell_period(None, False, "Dublin Airport") is None


# 2026 report p.79: fiscal years written as FY22 / FY25 / FY26.
GHG = [
    ["Scopes", "Base Year FY22", "FY25", "FY26", "%"],
    ["Total Scope 1 Emissions", "9,193,324", "16,536,228", "17,018,161", "3%"],
]


def test_fy_style_headers():
    from filings_agent.ingest.tables import years_in

    assert years_in("FY26") == [2026]
    assert years_in("FY 24 and FY'23") == [2024, 2023]
    assert years_in("2,024.5") == []          # a number, not a year
    t = normalise(GHG)
    assert t.periods[1:4] == [2022, 2025, 2026]


def test_fused_fy_columns_are_split():
    t = normalise([["", "FY25 FY26"], ["Load factor", "93% 94%"]])
    assert t.periods == [None, 2025, 2026]
    assert t.rows[0] == ["Load factor", "93%", "94%"]


def test_percentage_of_revenue_table_gets_percent_unit():
    t = normalise(COST_MIX)
    assert t.units == [None, "%", "%", "%"]  # "Operating profit/(loss) | 15" is 15%, not €15


def test_kpi_table_with_some_percent_rows_is_not_all_percent():
    t = normalise(OPERATING_DATA + [["Average fare (€)", "49.78", "41.12", "27.33 37.65", "37.46"]])
    assert t.units == [None, None, None, None, None, None]
