import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline import preprocessing  # noqa: E402


def _line(text, top, *, x=80, size=10, bold=False):
    advance = size / 2
    chars = [
        {"text": char, "size": size, "fontname": "Test-Bold" if bold else "Test-Regular",
         "x0": x + index * advance, "x1": x + (index + 1) * advance}
        for index, char in enumerate(text) if not char.isspace()
    ]
    return {"text": text, "chars": chars, "top": top, "bottom": top + size,
            "x0": x, "x1": chars[-1]["x1"]}


def _page(*regions):
    return SimpleNamespace(
        height=1000,
        chars=[char for region in regions for line in region for char in line["chars"]],
        regions=[SimpleNamespace(extract_text_lines=lambda lines=region, **_: lines)
                 for region in regions],
    )


def _extract(*pages):
    pdf = SimpleNamespace(metadata={"Title": "Projection Report"}, pages=pages)
    with (
        patch.dict(os.environ, {"VISION_FIGURES": "false", "VISION_OCR_MAX_PAGES": "0"}),
        patch.object(preprocessing.pdfplumber, "open", return_value=nullcontext(pdf)),
        patch.object(preprocessing, "_column_regions", side_effect=lambda page, _: page.regions),
        patch.object(preprocessing, "_find_figures", return_value=[]),
    ):
        return preprocessing.DocumentProcessor()._extract_pdf_by_columns("report.pdf")


_BODY = "These observations compare the reported estimates with previously published results. " * 3


def test_running_head_is_suppressed_even_outside_the_edge_band():
    head = "Embargo until 09:00 on June 10, 2024"
    different = "Embargo until 10:00 on June 10, 2024"
    cover = _page([_line(head, 85, bold=True), _line(_BODY, 125)])
    repeat = _page([_line(head, 50, bold=True), _line(_BODY, 125)])
    other = _page([_line(different, 85, bold=True), _line(_BODY, 125)])
    text = _extract(cover, repeat, repeat, repeat, repeat, other)
    assert f"[[H2:{head}]]" not in text
    assert text.count(head) == 5
    assert f"[[H2:{different}]]" in text


def test_numbered_table_title_joins_a_wrapped_clause_and_a_units_line():
    first = "Table 1. Survey results for regional banks and other financial institutions,"
    clause = "under their stated assumptions for the next reporting period"
    second = "Table 2. Average Historical Error Ranges"
    units = "(Percentage points)"
    text = _extract(
        _page([_line(first, 120, size=12, bold=True), _line(clause, 134, size=13, bold=True),
               _line(_BODY, 165)]),
        _page([_line(second, 120, size=12, bold=True)],
              [_line(units, 134, x=140, size=12, bold=True), _line(_BODY, 165)]),
    )
    assert f"[[H2:{first.replace('1.', '1')} {clause}]]" in text
    assert f"[[H2:Table 2 Average Historical Error Ranges {units}]]" in text
    assert f"[[H1:{clause}]]" not in text
    assert f"[[H1:{units}]]" not in text


def test_table_column_header_in_display_type_stays_in_the_body():
    header = "Variable          2024          2025"
    section = "Results for Phases 1 and 2"
    text = _extract(_page([
        _line("Table 2. Average Historical Error Ranges", 120, size=12, bold=True),
        _line(header, 162, size=12, bold=True),
        _line(section, 177, size=12, bold=True),
        _line(_BODY, 200),
    ]))
    assert header in text and f"[[H1:{header}]]" not in text
    assert f"[[H1:{section}]]" in text


def test_opening_figure_caption_supplies_the_section_on_a_figure_page():
    caption = "Figure 3.A. Distribution of reported estimates for the"
    continuation = "next reporting period"
    section = "Results and Discussion"
    text = _extract(
        _page([_line(caption, 100), _line(continuation, 112), _line(_BODY, 160)]),
        _page([_line(caption, 100), _line(section, 125, size=14, bold=True), _line(_BODY, 160)]),
    )
    assert text.count("[[H2:Figure 3.A Distribution of reported estimates for the next reporting period]]") == 1
    assert text.count("[[H2:Figure 3.A") == 1
    assert f"[[H1:{section}]]" in text


def test_recovered_text_columns_do_not_add_heading_markers():
    existing = _line("Existing Section", 600, size=14, bold=True)
    exposed = _line("Qualifying Child", 640, size=14, bold=True)
    page = _page([existing, _line(_BODY, 620)], [exposed, _line(_BODY, 660)])
    original = _page([existing, _line(f"other column text {exposed['text']}", 640)])

    def recovered_regions(page, layout):
        layout.original_trailing_boxes.append((0, 580, 612, 792))
        return page.regions

    with (
        patch.object(preprocessing, "_column_regions", side_effect=recovered_regions),
        patch.object(preprocessing, "_region", return_value=original.regions[0]),
        patch.object(preprocessing, "_find_figures", return_value=[]),
    ):
        lines = preprocessing._page_lines(page)

    assert [(text, level) for text, level, _ in lines if level] == [(existing["text"], 1)]
    assert (exposed["text"], 0, None) in lines
