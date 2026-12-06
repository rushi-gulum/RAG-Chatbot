import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline.storage import bm25_scores, keyword_terms  # noqa: E402


def test_keyword_terms_drop_stopwords_and_keep_form_names():
    terms = keyword_terms("How much do I enter per qualifying child under 17 in Step 3 of the W-4?")
    assert "w-4" in terms
    assert "17" in terms
    assert "qualifying" in terms
    for stopword in ("how", "do", "i", "the", "of", "in"):
        assert stopword not in terms


def test_keyword_terms_keep_money_amounts():
    # The dollar sign is dropped on both sides, so "$2,200" in a passage still matches.
    assert "2,200" in keyword_terms("Is it $2,200 per child?")


def test_keyword_terms_are_capped():
    assert len(keyword_terms(" ".join(f"word{i}" for i in range(40)))) <= 12


def test_bm25_ranks_the_form_line_first():
    texts = {
        "line": "Multiply the number of qualifying children under age 17 by $2,200. Step 3: Claim Dependent Credits",
        "intro": "For more information on each step, see the instructions. Step 1 asks for your name.",
        "other": "Your standard deduction depends on your filing status.",
    }
    scores = bm25_scores(keyword_terms("qualifying children under 17 Step 3"), texts)
    assert max(scores, key=scores.get) == "line"
    assert scores["other"] == 0


def test_bm25_prefix_matches_plural_forms():
    scores = bm25_scores(["child"], {"a": "qualifying children", "b": "no match here"})
    assert scores["a"] > 0
    assert scores["b"] == 0


def test_bm25_handles_empty_input():
    assert bm25_scores([], {"a": "text"}) == {"a": 0.0} or bm25_scores([], {"a": "text"}).get("a", 0) == 0
    assert bm25_scores(["term"], {}) == {}


def test_tables_without_full_stops_are_cut_to_chunk_size():
    from rag_pipeline.preprocessing import DocumentProcessor

    processor = DocumentProcessor()
    table = " ".join(f"$44,{i:03d} $120,100 $2,480.00 12%" for i in range(2000))  # no sentence breaks
    chunks = processor.chunk_text(table, {"filename": "p15t.pdf"})
    assert len(chunks) > 1
    longest = max(len(c["text"].split()) for c in chunks)
    assert longest <= processor.chunk_size + processor.chunk_overlap


def test_answer_budget_fits_the_groq_token_limit(monkeypatch=None):
    import os
    from rag_pipeline.llm_generator import LLMGenerator

    os.environ["LLM_TPM_LIMIT"] = "8000"
    small = [{"role": "user", "content": "x" * 3000}]
    large = [{"role": "user", "content": "x" * 18000}]
    generator = LLMGenerator.__new__(LLMGenerator)  # call through an instance, as the app does
    assert generator._fit_budget(small, 4096) == 4096
    budget = LLMGenerator._fit_budget(large, 4096)
    assert budget < 4096 and 18000 // 3 + budget <= 8000
    assert LLMGenerator._fit_budget([{"role": "user", "content": "x" * 60000}], 4096) == 512
    os.environ["LLM_TPM_LIMIT"] = "0"
    assert LLMGenerator._fit_budget(large, 4096) == 4096
    del os.environ["LLM_TPM_LIMIT"]


def test_chunks_carry_title_section_and_page_from_markers():
    from rag_pipeline.preprocessing import DocumentProcessor

    processor = DocumentProcessor()
    body = " ".join(f"word{i}" for i in range(200))
    raw = (
        "[[T:2026 Publication 15-T]]\n--- Page 12 ---\n[[P:12]]\n"
        "[[H1:Percentage Method Tables]]\n" + body + ".\n"
        "[[H2:Married Filing Jointly]]\n$44,100 $120,100 $2,480.00 12% $44,100"
    )
    chunks = processor.chunk_text(processor.clean_text(raw), {})
    assert not any("[[" in c["text"] for c in chunks)
    table = next(c for c in chunks if "$2,480.00" in c["text"])
    assert table["text"].startswith(
        "2026 Publication 15-T > Percentage Method Tables > Married Filing Jointly | "
    )
    assert table["metadata"]["page"] == 12
    assert "$2,480.00" not in chunks[0]["text"]  # the new section started a new chunk


def test_plain_text_chunks_have_no_header():
    from rag_pipeline.preprocessing import DocumentProcessor

    chunks = DocumentProcessor().chunk_text("Plain text without markers. Second sentence.", {})
    assert " | " not in chunks[0]["text"]
    assert "section" not in chunks[0]["metadata"] and "page" not in chunks[0]["metadata"]


def _line(text, size=9.0, bold=False):
    font = "Helvetica-Bold" if bold else "Helvetica"
    return {"text": text, "chars": [{"text": ch, "size": size, "fontname": font} for ch in text]}


def test_table_titles_are_headings_but_sentences_are_not():
    from rag_pipeline.preprocessing import _heading_level

    assert _heading_level(_line("Table 6. Standard Deduction Chart for Most People*", bold=True), 9.0) == 2
    assert _heading_level(_line("Worksheet 2: Figuring Your Credit", bold=True), 9.0) == 2
    # A sentence that mentions a table is body text, bold or not.
    assert _heading_level(_line("Table 8 to find the standard deduction amount. You may want", bold=True), 9.0) == 0
    assert _heading_level(_line("Table 6. Standard Deduction Chart for Most People"), 9.0) == 0  # plain type


def test_example_labels_are_not_section_headings():
    from rag_pipeline.preprocessing import _heading_level

    assert _heading_level(_line("Example 2—Child younger than your spouse", bold=True), 9.0) == 0
    assert _heading_level(_line("Tests To Be a Qualifying Child", bold=True), 9.0) == 2


def test_wrapped_column_headers_are_not_headings():
    from rag_pipeline.preprocessing import _is_open_ended

    # A bold column header that still stops mid-phrase once its lines are joined must not
    # replace the table's title; a heading that wrapped and was joined is a heading.
    assert _is_open_ended("If the Adjusted Annual Wage Amount on")
    assert _is_open_ended("If the Adjusted Annual Wage Amount on Worksheet 1A is:")
    assert _is_open_ended("Divorced or Separated Parents (or")
    assert not _is_open_ended("Standard Deduction for Dependents")
    assert not _is_open_ended("Single or Married Filing Separately")


def test_titles_of_a_set_of_schedules_sit_above_their_tables():
    from rag_pipeline.preprocessing import SET_LEVEL, _heading_level

    # A schedule set sits under its section; the filing-status labels inside it sit under the set.
    assert _heading_level(_line("STANDARD Withholding Rate Schedules", bold=True), 9.0) == SET_LEVEL
    assert _heading_level(_line("Form W-4, Step 2, Checkbox, Withholding Rate Schedules", bold=True), 9.0) == SET_LEVEL
    assert _heading_level(_line("Wage Bracket Method Tables", bold=True), 9.0) == SET_LEVEL
    assert _heading_level(_line("Head of Household", bold=True), 9.0) == 2


def test_table_labels_keep_their_section_and_set():
    from rag_pipeline.preprocessing import _apply_marker, _section_header

    state = {"page": None, "title": "Pub 15-T", "h1": None, "h2": None, "set": None, "group": None}
    for kind, value in [("P", "59"), ("H1", "Payroll Systems With Forms W-4 From 2020 or Later"),
                        ("H2", "WEEKLY Payroll Period"), ("H3", "STANDARD Withholding Rate Schedules"),
                        ("H2", "Married Filing Jointly")]:
        _apply_marker(state, kind, value)
    assert _section_header(state) == (
        "Pub 15-T > Payroll Systems With Forms W-4 From 2020 or Later > WEEKLY Payroll Period"
        " > STANDARD Withholding Rate Schedules > Married Filing Jointly"
    )
    _apply_marker(state, "P", "60")  # the next page starts its own set of tables
    _apply_marker(state, "H2", "BIWEEKLY Payroll Period")
    assert _section_header(state).endswith("From 2020 or Later > BIWEEKLY Payroll Period")


def _words_in_column(x0, x1, lines, words_per_line=7):
    """Synthetic words filling a column of `lines` lines from x0 to x1 (the last word ends at x1 - 4)."""
    step = (x1 - x0) / words_per_line
    return [
        {"text": "text", "x0": x0 + i * step, "x1": x0 + i * step + step - 4,
         "top": 40 + 12 * row, "bottom": 49 + 12 * row, "size": 9}
        for row in range(lines) for i in range(words_per_line)
    ]


def test_a_page_in_three_text_columns_is_read_column_by_column():
    from rag_pipeline.preprocessing import _split_columns

    words = (_words_in_column(36, 200, 50) + _words_in_column(212, 396, 50)
             + _words_in_column(408, 576, 50))
    boxes = _split_columns(words, (0, 0, 612, 792), depth=0)
    assert len(boxes) == 3
    # Each cut falls in a gap between columns: 196-212 and 392-408.
    edges = sorted(box[0] for box in boxes)
    assert edges[0] == 0 and 196 <= edges[1] <= 212 and 392 <= edges[2] <= 408


def test_three_text_columns_below_a_table_use_their_own_gutters():
    from rag_pipeline.preprocessing import _split_columns

    table = _words_in_column(36, 305, 20) + _words_in_column(317, 576, 20)
    footnote = dict(text="Footnote", x0=36, x1=576, top=290, bottom=299, size=9)

    def lower(words, offset=300):
        return [dict(word, top=word["top"] + offset, bottom=word["bottom"] + offset) for word in words]

    # A wide gap in four middle-column lines lines up with the table gutter.
    middle = lower(_words_in_column(219, 390, 6))
    middle += lower(_words_in_column(219, 297, 4, 3) + _words_in_column(319, 390, 4, 3), 372)
    middle += lower(_words_in_column(219, 390, 6), 420)
    words = table + [footnote] + middle
    words += lower(_words_in_column(36, 211, 16) + _words_in_column(402, 576, 16))

    boxes = _split_columns(words, (0, 0, 612, 792), depth=0)
    table_left, table_right, across, left, middle, right = boxes
    assert 301 <= table_left[2] == table_right[0] <= 317
    assert across[0] == 0 and across[2] == 612
    assert left[1] == middle[1] == right[1] == across[3]
    assert 207 <= left[2] == middle[0] <= 219
    assert 386 <= middle[2] == right[0] <= 402
    assert left[3] == middle[3] == right[3] == 792


def test_a_table_inside_a_column_keeps_its_rows_together():
    from rag_pipeline.preprocessing import _split_columns

    # Text on the left; on the right a two-column table: a label, then an amount.
    labels = [{"text": "Single", "x0": 330, "x1": 380, "top": 40 + 12 * r, "bottom": 49 + 12 * r, "size": 9}
              for r in range(50)]
    amounts = [{"text": "$2,200", "x0": 520, "x1": 560, "top": 40 + 12 * r, "bottom": 49 + 12 * r, "size": 9}
               for r in range(50)]
    words = _words_in_column(36, 300, 50) + labels + amounts
    boxes = _split_columns(words, (0, 0, 612, 792), depth=0)
    assert len(boxes) == 2  # the text column and the whole table


def _table_sides():
    labels = _words_in_column(36, 270, 12, words_per_line=3)
    values = [
        dict(word, text="$2,480.00")
        for word in _words_in_column(330, 570, 12, words_per_line=3)
    ]
    return labels, values


def test_a_full_width_label_value_table_keeps_its_rows_together():
    from rag_pipeline.preprocessing import _split_columns

    labels, values = _table_sides()
    box = (0, 0, 612, 792)
    assert _split_columns(labels + values, box, depth=0) == [box]


def test_aligned_numeric_tables_still_split_at_the_gutter():
    from rag_pipeline.preprocessing import _split_columns

    labels, values = _table_sides()
    amounts = [dict(word, text="$44,100") for word in labels]
    assert len(_split_columns(amounts + values, (0, 0, 612, 792), depth=0)) == 2


def test_labels_beside_unaligned_amounts_still_split():
    from rag_pipeline.preprocessing import _split_columns

    labels, values = _table_sides()
    offset_values = [dict(word, top=word["top"] + 5, bottom=word["bottom"] + 5) for word in values]
    assert len(_split_columns(labels + offset_values, (0, 0, 612, 792), depth=0)) == 2


def test_a_text_column_beside_a_numeric_table_still_splits():
    from rag_pipeline.preprocessing import _split_columns

    _, values = _table_sides()
    left = _words_in_column(36, 270, 12)
    assert len(_split_columns(left + values, (0, 0, 612, 792), depth=0)) == 2


def test_numbered_sections_keep_their_punctuation_and_hierarchy():
    from rag_pipeline.preprocessing import DocumentProcessor, _heading_level, _marker_text

    chapter = "3. Deep Residual Learning"
    subsection = "3.1. Residual Learning"
    assert _heading_level(_line(chapter, size=10.8, bold=True), 9.0) == 1
    assert _heading_level(_line(subsection, bold=True), 9.0) == 2
    assert _heading_level(_line("1 Introduction", size=11.0, bold=True), 9.0) == 1
    assert _heading_level(_line("3.1. A plain numbered paragraph"), 9.0) == 0
    assert _heading_level(_line("3.1. A heading. Its body follows", bold=True), 9.0) == 0
    for heading in (chapter, subsection):
        assert _marker_text(heading) == heading
    processor = DocumentProcessor()
    intro = " ".join(["method"] * 90)
    chunks = processor.chunk_text(f"[[T:Paper]] [[H1:{chapter}]] {intro}. [[H2:{subsection}]] The method works.")
    assert chunks[-1]["metadata"]["section_path"] == f"Paper > {chapter} > {subsection}"


def test_nimbus_medium_counts_as_bold_for_numbered_paper_headings():
    from rag_pipeline.preprocessing import _heading_level

    for text, level in (("3 BERT", 1), ("3.2.1 Scaled Dot-Product Attention", 2)):
        line = _line(text, size=10 if level == 1 else 9)
        for char in line["chars"]:
            char["fontname"] = "ABCDEF+NimbusRomNo9L-Medi"
        assert _heading_level(line, 9.0) == level


def test_numbered_irs_contents_and_display_titles_use_the_existing_heading_rule():
    from rag_pipeline.preprocessing import _heading_level

    text = "6. Alternative Methods for Figuring"
    assert _heading_level(_line(text, size=10, bold=True), 10) == 0
    assert _heading_level(_line(text, size=17, bold=True), 10) == 0


def test_figure_labels_do_not_supply_section_headings():
    from rag_pipeline.preprocessing import _is_figure_heading

    figures = [((120, 84, 505, 302), None)]
    bert_label = dict(_line("MNLI NER SQuAD", bold=True), x0=150, x1=250, top=90, bottom=100)
    rotated_label = dict(_line(">SOE<", size=13), x0=474, x1=484, top=185, bottom=215)
    assert _is_figure_heading(bert_label, figures, "Helvetica")
    assert _is_figure_heading(rotated_label, figures, "Helvetica")


def test_top_figure_label_is_distinguished_from_the_papers_heading():
    from rag_pipeline.preprocessing import _is_figure_heading

    figures = [((120, 84, 505, 302), None)]
    label = dict(_line("Input-Input Layer5", size=16, bold=True), x0=108, x1=251, top=67, bottom=83)
    heading = dict(_line("Attention Visualizations", size=12, bold=True), x0=108, x1=231, top=73, bottom=85)
    for char in label["chars"]:
        char["fontname"] = "XYZ+Arial-BoldMT"
    assert _is_figure_heading(label, figures, "Helvetica")
    assert not _is_figure_heading(heading, figures, "Helvetica")


def test_wrapped_pdf_title_matches_the_complete_heading_in_the_chunk_path():
    from types import SimpleNamespace

    from rag_pipeline.preprocessing import DocumentProcessor, _pdf_title

    first = dict(_line("BERT: Pre-training of Deep Bidirectional Transformers for", size=14.35),
                 x0=117, x1=481, top=70, bottom=84.35)
    second = dict(_line("Language Understanding", size=14.35),
                  x0=221, x1=377, top=86, bottom=100.35)
    author = dict(_line("Author Name", size=11), x0=245, x1=353, top=105, bottom=116)
    page = SimpleNamespace(extract_text_lines=lambda **_: [first, second, author])
    title = _pdf_title(SimpleNamespace(metadata={}, pages=[page]))
    complete = first["text"] + " " + second["text"]
    assert title == complete
    chunks = DocumentProcessor().chunk_text(f"[[T:{title}]] [[H1:{complete}]] Abstract text.")
    assert chunks[0]["metadata"]["section_path"] == complete


def test_section_path_uses_the_dated_title_once():
    from rag_pipeline.preprocessing import _section_header

    printed = "Summary of Economic Projections"
    title = printed + ", September 18, 2024"
    assert _section_header({"title": title, "h1": printed}, [printed]) == title


def test_appendix_path_uses_the_title_once():
    from rag_pipeline.preprocessing import _section_header

    title = "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    appendix = f'Appendix for "{title}"'
    assert _section_header({"title": title, "h1": appendix}) == f"{title} > Appendix"
    assert _section_header({"title": title, "h1": "References"}, [appendix]).endswith("References; Appendix")


def test_a_short_section_running_into_the_next_names_both():
    from rag_pipeline.preprocessing import DocumentProcessor

    relationship = "The child must be your son or daughter or a descendant of them. " * 6  # about 70 words
    age = "The child must be under age 19 or a student under age 24 at the end of the year. " * 6
    text = (
        "[[T:Pub 501]] [[H1:Qualifying Child]] [[H2:Relationship Test]] " + relationship
        + " [[H2:Age Test]] " + age
    )
    chunks = DocumentProcessor(chunk_size=350, chunk_overlap=50).chunk_text(text, {})
    assert len(chunks) == 1  # too short to split
    assert chunks[0]["text"].startswith("Pub 501 > Qualifying Child > Relationship Test; Age Test | ")


def test_section_header_drops_parents_before_later_sections_when_long():
    from rag_pipeline.preprocessing import _section_header

    state = {"title": "T" * 120, "h1": "Section", "h2": "Sub", "set": None, "group": None}
    header = _section_header(state, ["Next " * 30])
    assert header.endswith("; " + "Next " * 30)
    assert not header.startswith("T")  # the title was dropped first


def test_each_chunk_carries_its_structure_as_metadata():
    from rag_pipeline.preprocessing import DocumentProcessor

    prose = "The child must be under age 19 or a student under age 24 at the end of the year. " * 25
    rows = "$44,100 $120,100 $2,480.00 12% $44,100 " * 40
    text = (
        "[[P:12]] [[T:Pub 501]] [[H1:Qualifying Child]] [[H2:Age Test]] " + prose
        + " [[P:13]] " + prose
        + " [[H3:STANDARD Withholding Rate Schedules]] [[H2:Married Filing Jointly]] " + rows
    )
    chunks = DocumentProcessor(chunk_size=350, chunk_overlap=50).chunk_text(text, {"filename": "p501.pdf"})
    first, last = chunks[0]["metadata"], chunks[-1]["metadata"]

    assert first["doc_title"] == "Pub 501" and first["chapter"] == "Qualifying Child"
    assert first["section"] == "Age Test" and first["sections"] == ["Age Test"]
    assert first["content_type"] == "text" and first["token_estimate"] > first["word_count"]
    assert first["page"] == first["page_start"] == 12

    spanning = [c["metadata"] for c in chunks if c["metadata"]["page_end"] != c["metadata"]["page_start"]]
    assert spanning and spanning[0]["pages"] == [12, 13]

    assert last["content_type"] == "table"
    assert last["table_set"] == "STANDARD Withholding Rate Schedules"
    assert last["table_label"] == "Married Filing Jointly"

    assert "prev_chunk_id" not in first and "next_chunk_id" not in last
    for before, after in zip(chunks, chunks[1:]):
        assert before["metadata"]["next_chunk_id"] == after["metadata"]["chunk_id"]
        assert after["metadata"]["prev_chunk_id"] == before["metadata"]["chunk_id"]
    assert all(c["metadata"]["chunk_count"] == len(chunks) for c in chunks)
