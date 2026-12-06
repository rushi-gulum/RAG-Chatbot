import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import importlib.util
import os
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

from rag_pipeline import preprocessing  # noqa: E402


_ABOVE = "This body sentence appears before the graphic on the page."
_BELOW = "This body sentence appears after the graphic on the page."
_CAPTION = "Figure 1: Validation accuracy by epoch."
_DESCRIPTION = "Line chart. Axes: Epoch and Accuracy (%). Accuracy increases to 90%."
_LARGE = (108, 130, 360, 280)
_TINY = (108, 130, 130, 152)
_TABLE = (108, 135, 360, 270)
_TABLE_LINES = (
    [(x, 135, x, 270) for x in (108, 192, 276, 360)]
    + [(108, y, 360, y) for y in (135, 180, 225, 270)]
)


def _coords(box):
    return dict(zip(("x0", "top", "x1", "bottom"), box))


def _text_rows(caption, table, extra_rows):
    rows = [(72, 88, _ABOVE), (72, 365, _BELOW)]
    if caption:
        rows.append((108, 290, caption))
    if table:
        rows.extend((x + 4, y + 12, str(i + j)) for i, x in enumerate((108, 192, 276))
                    for j, y in enumerate((135, 180, 225)))
    return sorted([*rows, *extra_rows], key=lambda row: row[1])


class _FakePage:
    bbox = (0, 0, 612, 792)
    width, height = 612, 792

    def __init__(self, page_number, *, images, caption, table, vector, rows, rules):
        self.page_number = page_number
        self.images = [_coords(box) for box in images]
        self.curves = []
        self.rects = []
        self.lines = [_coords(box) for box in _TABLE_LINES] if table else []
        if vector:
            self.lines.extend(_coords(box) for box in ((108, 130, 108, 280), (108, 280, 360, 280)))
            self.curves.append(_coords((108, 130, 360, 280)))
        self.lines.extend(_coords(box) for box in rules)
        self.horizontal_edges = [line for line in self.lines if line["top"] == line["bottom"]]
        self.tables = [SimpleNamespace(bbox=_TABLE, extract=lambda: [["A", "B"], ["1", "2"]])] if table else []
        self.text_lines = []
        for x, top, text in _text_rows(caption, table, rows):
            chars = [dict(_coords((x + i * 4, top, x + (i + 1) * 4, top + 10)),
                          object_type="char", text=char, size=10, fontname="Helvetica")
                     for i, char in enumerate(text)]
            self.text_lines.append(dict(_coords((x, top, x + len(text) * 4, top + 10)),
                                        text=text, chars=chars))
        self.chars = [char for line in self.text_lines for char in line["chars"]]

    def filter(self, predicate):
        return SimpleNamespace(extract_text_lines=lambda **_: [
            line for line in self.text_lines if predicate(line["chars"][0])
        ])

    def extract_text_lines(self, **_):
        return self.text_lines

    def extract_words(self, **_):
        return [dict(_coords(preprocessing._bounds(line)), text=line["text"], size=10)
                for line in self.text_lines]

    def find_tables(self):
        return self.tables

    def crop(self, box):
        return SimpleNamespace(to_image=lambda resolution: SimpleNamespace(
            original=Image.new("RGB", tuple(round(side * resolution / 72)
                                            for side in preprocessing._box_size(box)))
        ))


def _write_pdf(path, pages):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    pdf = Canvas(str(path), pagesize=(612, 792))
    pdf.setTitle("Test document")
    image = ImageReader(Image.new("RGB", (30, 30), "blue"))
    for page in pages:
        for x, top, right, bottom in page["images"]:
            pdf.drawImage(image, x, 792 - bottom, width=right - x, height=bottom - top)
        rules = _TABLE_LINES if page["table"] else []
        for x, top, right, bottom in [*rules, *page["rules"]]:
            pdf.line(x, 792 - top, right, 792 - bottom)
        if page["vector"]:
            pdf.line(108, 662, 108, 512)
            pdf.line(108, 512, 360, 512)
            pdf.bezier(108, 512, 180, 512, 240, 662, 360, 662)
        for x, top, text in _text_rows(page["caption"], page["table"], page["rows"]):
            pdf.drawString(x, 792 - top - 8, text)
        pdf.showPage()
    pdf.save()


def _page(*, images=(), caption=None, table=False, vector=False, rows=(), rules=()):
    return dict(images=images, caption=caption, table=table, vector=vector, rows=rows, rules=rules)


def _extract(pages, *, enabled="true", limit="40", credentials=True, fail_first=False):
    calls = []

    def vision(image, prompt, *, max_tokens):
        calls.append((prompt, max_tokens))
        assert image.startswith(b"\xff\xd8")
        if fail_first and len(calls) == 1:
            raise RuntimeError("Simulated vision failure")
        return _DESCRIPTION

    settings = {
        "VISION_FIGURES": enabled,
        "VISION_FIGURE_MAX": limit,
        "VISION_FIGURE_WORKERS": "1",
        "VISION_OCR": "false",
        "CLOUDFLARE_ACCOUNT_ID": "test-account" if credentials else "",
        "CLOUDFLARE_API_TOKEN": "test-token" if credentials else "",
    }
    previous_env = {key: os.environ.get(key) for key in settings}
    original_vision = preprocessing._vision_request
    original_open = preprocessing.pdfplumber.open
    try:
        os.environ.update(settings)
        preprocessing._vision_request = vision
        processor = preprocessing.DocumentProcessor()
        if importlib.util.find_spec("reportlab") is not None:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "figures.pdf"
                _write_pdf(path, pages)
                return processor._extract_pdf_by_columns(path), calls
        fake_pages = [_FakePage(index, **page) for index, page in enumerate(pages, 1)]
        preprocessing.pdfplumber.open = lambda _: nullcontext(
            SimpleNamespace(metadata={"Title": "Test document"}, pages=fake_pages)
        )
        return processor._extract_pdf_by_columns("figures.pdf"), calls
    finally:
        preprocessing._vision_request = original_vision
        preprocessing.pdfplumber.open = original_open
        for key, previous in previous_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def test_large_image_is_described_in_reading_order_with_its_caption():
    text, calls = _extract([_page(images=[_LARGE], caption=_CAPTION)])
    figure_line = f"[Figure] {_CAPTION} {_DESCRIPTION}"
    assert figure_line in text.splitlines()
    assert text.index(_ABOVE) < text.index(figure_line) < text.index(_BELOW)
    assert calls == [(preprocessing._FIGURE_PROMPT, 700)]


def test_tiny_image_is_ignored():
    text, calls = _extract([_page(images=[_TINY])])
    assert "[Figure]" not in text and not calls


def test_table_grid_is_ignored_even_with_an_overlapping_image():
    text, calls = _extract([_page(images=[_LARGE], table=True)])
    assert "[Figure]" not in text and not calls


def test_dense_table_without_a_detectable_grid_is_ignored():
    row_text = "Wages 123,456 12,345 05,678 $10.50"
    rows = [(118, 141 + index * 17, row_text) for index in range(8)]
    text, calls = _extract([_page(vector=True, rows=rows)])
    assert row_text in text
    assert "[Figure]" not in text and not calls


def test_page_sized_region_is_ignored_even_with_sparse_text():
    text, calls = _extract([_page(images=[(24, 24, 588, 768)])])
    assert _ABOVE in text and _BELOW in text
    assert "[Figure]" not in text and not calls


def test_narrow_ruled_column_of_blank_answer_fields_is_ignored():
    rules = [(108, y, 182, y) for y in (136, 167, 198, 229, 260, 291)]
    rules += [(x, 136, x, 291) for x in (108, 182)]
    rows = [(114, y, "$") for y in (145, 176, 207, 238, 269)]
    text, calls = _extract([_page(rules=rules, rows=rows)])
    assert "[Figure]" not in text and not calls


def test_sparse_chart_keeps_its_caption_across_a_title_gap():
    rows = [(108, 78, _CAPTION), (132, 113, "Validation accuracy"), (118, 150, "90%")]
    text, calls = _extract([_page(table=True, vector=True, rows=rows)])
    assert f"[Figure] {_CAPTION} {_DESCRIPTION}" in text
    assert calls == [(preprocessing._FIGURE_PROMPT, 700)]


def test_figures_false_skips_vision_and_keeps_the_original_text():
    text, calls = _extract([_page(images=[_LARGE], caption=_CAPTION)], enabled="false")
    baseline, _ = _extract([_page(caption=_CAPTION)], enabled="false")
    assert text == baseline and not calls


def test_failing_vision_call_skips_only_that_figure():
    other_caption = "Chart 2: Test accuracy by epoch."
    text, calls = _extract([_page(images=[_LARGE], caption=_CAPTION),
                            _page(images=[_LARGE], caption=other_caption)], fail_first=True)
    assert f"[Figure] {_CAPTION}" not in text
    assert _CAPTION in text and f"[Figure] {other_caption} {_DESCRIPTION}" in text
    assert len(calls) == 2


def test_figures_without_credentials_skip_vision():
    text, calls = _extract([_page(images=[_LARGE])], credentials=False)
    assert "[Figure]" not in text and not calls


def test_figure_limit_applies_across_pages():
    text, calls = _extract([_page(images=[_LARGE]), _page(images=[_LARGE])], limit="1")
    assert text.count("[Figure] ") == len(calls) == 1


def test_vector_drawing_is_described_without_a_caption():
    text, calls = _extract([_page(vector=True)])
    assert f"[Figure] {_DESCRIPTION}" in text and len(calls) == 1


if __name__ == "__main__":
    import inspect
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
        except Exception as error:
            failed += 1
            print("FAIL", name, repr(error))
    print(len(tests) - failed, "passed", failed, "failed")
