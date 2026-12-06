import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def _get_text_processor():
    try:
        from rag_pipeline.preprocessing import DocumentProcessor
    except ImportError as exc:
        assert False, f"Failed to import DocumentProcessor from rag_pipeline.preprocessing: {exc}"
    return DocumentProcessor()


def _get_normalize_citations():
    try:
        from rag_pipeline.llm_generator import normalize_citations
    except ImportError as exc:
        assert False, f"Failed to import normalize_citations from rag_pipeline.llm_generator: {exc}"
    return normalize_citations


def test_clean_text_preserves_word_boundaries():
    processor = _get_text_processor()
    assert processor.clean_text("The total cost is low.") == "The total cost is low."


def test_clean_text_preserves_spaces():
    processor = _get_text_processor()
    assert processor.clean_text("Search Console setup is included.") == "Search Console setup is included."


def test_clean_text_collapses_multiple_spaces():
    processor = _get_text_processor()
    assert processor.clean_text("Multiple   spaces   here.") == "Multiple spaces here."


def test_clean_text_strips_leading_and_trailing_whitespace():
    processor = _get_text_processor()
    assert processor.clean_text("   trimmed text   ") == "trimmed text"


def test_normalize_citations_fullwidth_brackets():
    normalize_citations = _get_normalize_citations()
    result = normalize_citations("Fees apply 【4】.")
    assert "[4]" in result
    assert "【" not in result


def test_normalize_citations_fullwidth_square_brackets():
    normalize_citations = _get_normalize_citations()
    result = normalize_citations("Fees ［2］")
    assert "[2]" in result


def test_normalize_citations_fullwidth_with_line_range():
    normalize_citations = _get_normalize_citations()
    result = normalize_citations("【4†L1-L3】")
    assert "[4]" in result


def test_normalize_citations_keeps_existing_ascii_citation():
    normalize_citations = _get_normalize_citations()
    result = normalize_citations("Existing [1] citation.")
    assert "[1]" in result


def test_normalize_citations_source_phrase():
    normalize_citations = _get_normalize_citations()
    result = normalize_citations("see Source 3")
    assert "[3]" in result


def test_normalize_citations_leaves_plain_text_unchanged():
    normalize_citations = _get_normalize_citations()
    text = "Plain text without any citations."
    assert normalize_citations(text) == text


def test_clean_text_keeps_minus_signs_ranges_and_table_symbols():
    from rag_pipeline.preprocessing import DocumentProcessor

    cleaned = DocumentProcessor().clean_text(
        "All households 69,240 600 *–14.1 0.23 | 2024–27 | ± 1.4 | ≥ 65 | − 3 | €5"
    )
    # A dropped minus sign turns a 14.1 percent fall into a rise.
    assert "*-14.1" in cleaned
    assert "2024-27" in cleaned and "± 1.4" in cleaned and "≥ 65" in cleaned
    assert "- 3" in cleaned and "€5" in cleaned
