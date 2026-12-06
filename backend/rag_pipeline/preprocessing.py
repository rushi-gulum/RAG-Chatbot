import PyPDF2
import numpy as np
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import uuid
from datetime import datetime

import base64
import io
import logging
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field

from rag_pipeline import cf_accounts, vision_cache

logger = logging.getLogger(__name__)

# pdfplumber gives word positions, used to keep side-by-side columns and tables apart.
try:
    import pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:
    _PDFPLUMBER_AVAILABLE = False

# python-docx is optional; DOCX support is disabled if not installed
try:
    import docx as _docx
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False

_TEXT_TRANSLATIONS = str.maketrans({
    '‘': "'", '’': "'", '“': '"', '”': '"',
    'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
    # Typeset minus signs and dashes: the Census tables print a 14.1 percent drop as "*–14.1"
    # and the Fed writes "2024–27"; dropping the dash flips the sign or merges the years.
    '−': '-', '–': '-', '‒': '-', '‐': '-', '‑': '-', '—': ' - ',
})
# Symbols that carry meaning in tables and figures ("± 1.4", "≥ 65", "2.3 · 10^19", "€", "°F"),
# kept by clean_text along with ordinary punctuation.
_KEPT_SYMBOLS = "±≤≥×·÷°€£¥¢§µ"

class DocumentProcessor:
    def __init__(self, chunk_size=350, chunk_overlap=50, max_tokens_per_chunk=512):
        """
        Initialize document processor for RAG pipeline
        
        Args:
            chunk_size: Number of words per chunk
            chunk_overlap: Number of words to overlap between chunks
            max_tokens_per_chunk: Maximum tokens per chunk for embedding models
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_tokens_per_chunk = max_tokens_per_chunk

    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF, keeping side-by-side columns and tables apart when pdfplumber
        is installed, and falling back to plain pypdf extraction otherwise.
        """
        if _PDFPLUMBER_AVAILABLE:
            try:
                return self._extract_pdf_by_columns(file_path)
            except Exception as e:
                logger.warning(f"Column-aware PDF extraction failed, using plain extraction: {e}")
        return self._extract_pdf_plain(file_path)

    def _extract_pdf_by_columns(self, file_path: str) -> str:
        """Read each page region by region, and mark page numbers and headings.

        Markers ([[P:n]], [[H1:...]], [[H2:...]]) survive cleaning; chunk_text turns them into
        each chunk's page number and a "title > section > subsection" line at its start.
        """
        ocr_budget = int(os.getenv("VISION_OCR_MAX_PAGES", "20"))
        figure_budget = 0
        if os.getenv("VISION_FIGURES", "true").lower() != "false" and _vision_credentials():
            figure_budget = _figure_setting("VISION_FIGURE_MAX", 40, minimum=0)
        figure_jobs = {}
        pages = []  # (page_num, [(text, level, edge_key)]) or (page_num, ocr_text)
        with pdfplumber.open(file_path) as pdf, ExitStack() as figure_resources:
            executor = None
            if figure_budget:
                workers = min(figure_budget, _figure_setting("VISION_FIGURE_WORKERS", 4, minimum=1))
                try:
                    executor = figure_resources.enter_context(ThreadPoolExecutor(max_workers=workers))
                except Exception as error:
                    logger.warning("Could not start figure descriptions (%s)", type(error).__name__)
            title = _pdf_title(pdf)
            for page_num, page in enumerate(pdf.pages, 1):
                layout = _PageLayout() if executor is not None and figure_budget else None
                lines = _page_lines(page, layout)
                text_length = sum(len(t) for t, _, _ in lines)
                # A page with next to no text layer is a scan or a picture: read it with a vision model.
                if text_length < 40 and ocr_budget > 0:
                    ocr_text = _ocr_page(page)
                    if ocr_text:
                        ocr_budget -= 1
                        pages.append((page_num, ocr_text))
                        continue
                if layout is not None and lines:
                    jobs, attempted = _queue_figures(page, layout, executor, figure_budget)
                    figure_budget -= attempted
                    if jobs:
                        figure_jobs[page_num] = jobs
                pages.append((page_num, lines))

        # Running heads and footers ("12 Publication 501 (2025)") repeat on page after page with
        # only the page number changing, or on most pages; they are not section headings. A table title
        # repeated on the few pages of its table is kept.
        edge_counts: Dict[str, int] = {}
        edge_variants: Dict[str, set] = {}
        for _, lines in pages:
            if isinstance(lines, list):
                for line_text, _, key in lines:
                    if key:
                        edge_variants.setdefault(key, set()).add(line_text)
                for key in {key for _, _, key in lines if key}:
                    edge_counts[key] = edge_counts.get(key, 0) + 1
        running = {
            key for key, n in edge_counts.items()
            if n > 3 and (len(edge_variants[key]) > 1 or n > 0.3 * len(pages))
        }
        # The same running head can sit below the edge band on a cover or a different layout.
        running_text = {line for key in running for line in edge_variants[key]}

        text = f"[[T:{_marker_text(title)}]]\n" if title else ""
        for page_num, lines in pages:
            if isinstance(lines, str):
                text += f"\n--- Page {page_num} ---\n[[P:{page_num}]]\n{lines}"
                continue
            if page_num in figure_jobs:
                lines = _insert_figures(lines, figure_jobs[page_num])
            out = []
            first_content = True
            for line_text, level, _ in lines:
                if line_text and line_text not in running_text and not line_text.startswith("[Figure] "):
                    # A figure-only page can take its section from a body-size caption.
                    # A figure beside a real section heading stays a caption in the body.
                    if (first_content and not level and _NUMBERED_FIGURE_TITLE.match(line_text)
                            and not any(other_level and other_text not in running_text
                                        for other_text, other_level, _ in lines)):
                        level = 2
                    first_content = False
                    if level:
                        out.append(f"[[H{level}:{_marker_text(line_text)}]]")
                out.append(line_text)
            if out:
                text += f"\n--- Page {page_num} ---\n[[P:{page_num}]]\n" + "\n".join(out)
        return text

    def _extract_pdf_plain(self, file_path: str) -> str:
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text.strip():  # Only add non-empty pages
                        text += f"\n--- Page {page_num + 1} ---\n"
                        text += page_text
            return text
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")

    def extract_text_from_docx(self, file_path: str) -> str:
        """
        Extract raw text from a DOCX file using python-docx.
        Paragraphs are joined with newlines to preserve document structure.
        """
        if not _DOCX_AVAILABLE:
            raise ImportError(
                "python-docx is required for DOCX support. "
                "Install it with: pip install python-docx"
            )
        try:
            doc = _docx.Document(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n".join(paragraphs)
        except Exception as e:
            raise Exception(f"Error extracting text from DOCX: {str(e)}")

    def extract_text_from_txt(self, file_path: str) -> str:
        """
        Extract raw text from a plain-text file.
        Falls back to latin-1 if the file is not valid UTF-8.
        """
        try:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()
        except Exception as e:
            raise Exception(f"Error extracting text from TXT: {str(e)}")

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text while preserving semantic meaning
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Strip extraction markers and repair hyphenated line wraps before flattening whitespace.
        text = re.sub(r'^--- Page \d+ ---[ \t]*\r?$', '', text, flags=re.MULTILINE)
        text = re.sub(r'(?<=[A-Za-z]{2})[-\u00ad][ \t]*\r?\n[ \t]*(?=[a-z]{2})', '', text)
        text = text.translate(_TEXT_TRANSLATIONS)

        # Remove unwanted special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\'\/\\\@\#\$\%\^\&\*\+\=\~\`' + _KEPT_SYMBOLS + ']', '', text)

        # Clean up extra spaces around punctuation
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([\.!?;:])', r'\1', text)

        return text.strip()

    def segment_sentences(self, text: str) -> List[str]:
        """
        Simple sentence segmentation to maintain coherent chunks
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting on common punctuation
        sentences = re.split(r'[.!?]+\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        # Tables and lists have no sentence punctuation, so one "sentence" can span many pages.
        # Cut those into chunk-sized pieces so no chunk grows past chunk_size (plus overlap).
        pieces = []
        for sentence in sentences:
            words = sentence.split()
            if len(words) <= self.chunk_size:
                pieces.append(sentence)
                continue
            for start in range(0, len(words), self.chunk_size):
                pieces.append(' '.join(words[start:start + self.chunk_size]))
        return pieces

    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Break text into overlapping chunks with metadata
        
        Args:
            text: Clean text to chunk
            metadata: Base metadata to attach to each chunk
            
        Returns:
            List of chunks with metadata
        """
        if not text:
            return []

        # Page and heading markers from PDF extraction: keep each one a single "word" so that
        # cutting long sentences never splits one.
        text = _MARKER.sub(lambda m: m.group(0).replace(" ", "\x01"), text)
        sentences = [
            sentence
            for part in re.split(r"(?=\[\[H[123]:)", text)
            for sentence in self.segment_sentences(part)
        ]

        state: Dict[str, Any] = {"page": None, "title": None, "h1": None, "h2": None, "set": None, "group": None}
        start_state = dict(state)
        chunks = []
        current_chunk: List[str] = []
        current_word_count = 0
        # Sections that begin inside the current chunk without starting a new one.
        later_sections: List[str] = []
        chunk_pages: set = set()
        # A heading line with no words of its own ("[[H3:Rate Schedules]]" right before
        # "[[H2:Married Filing Jointly]]") passes its signal on to the next line with words.
        pending_section = pending_tables = False

        def finish_chunk():
            body = ' '.join(current_chunk)
            # "Publication 15-T > STANDARD Withholding Rate Schedules > Married Filing Jointly":
            # without it a chunk of table rows is only numbers, and neither the embedding nor
            # the keyword search can tell what the numbers are.
            header = _section_header(start_state, later_sections)
            chunk_text = f"{header} | {body}" if header else body
            chunk_metadata = self._create_chunk_metadata(chunk_text, metadata, len(chunks))
            chunk_metadata.update(_structure_metadata(start_state, later_sections, chunk_pages, body, chunk_text))
            if header:
                chunk_metadata["section_path"] = header
            chunks.append({"text": chunk_text, "metadata": chunk_metadata})

        for sentence in sentences:
            sentence_words = []
            new_section = pending_section or sentence.startswith(("[[H1:", "[[H2:", "[[H3:"))
            starts_tables = pending_tables or sentence.startswith("[[H3:")
            for word in sentence.split():
                word = word.replace("\x01", " ")
                marker = _MARKER.fullmatch(word)
                if marker:
                    _apply_marker(state, marker.group(1), marker.group(2).strip())
                else:
                    sentence_words.append(word)
            if not sentence_words:
                pending_section, pending_tables = new_section, starts_tables
                continue
            pending_section = pending_tables = False

            # A new section starts a new chunk (unless the current one is still small), so a
            # chunk's header describes what is in it. A set of schedules or tables always does:
            # a small chunk would otherwise carry its rows under the previous section's name.
            # The bar is a quarter of a chunk: at a third, Publication 501's "Age Test" (starting
            # 111 words into "Relationship Test") was buried in that chunk and never retrieved.
            if current_chunk and (starts_tables or (new_section and current_word_count >= self.chunk_size // 4)):
                finish_chunk()
                current_chunk = list(sentence_words)
                current_word_count = len(current_chunk)
                start_state = dict(state)
                later_sections = []
                chunk_pages = set()
            # If adding this sentence exceeds chunk size, finalize current chunk
            elif current_word_count + len(sentence_words) > self.chunk_size and current_chunk:
                finish_chunk()
                # Start new chunk with overlap
                current_chunk = current_chunk[-self.chunk_overlap:] + sentence_words
                current_word_count = len(current_chunk)
                start_state = dict(state)
                later_sections = []
                chunk_pages = set()
            else:
                if not current_chunk:
                    start_state = dict(state)
                elif new_section:
                    # A short section ("Relationship Test") runs on into the next ("Age Test"):
                    # name both in the header, or the second one's rules sit under the first name.
                    name = _most_specific(state)
                    if name and name not in later_sections and name != _most_specific(start_state):
                        later_sections.append(name)
                current_chunk.extend(sentence_words)
                current_word_count += len(sentence_words)
            if state["page"] is not None:
                chunk_pages.add(state["page"])

        if current_chunk:
            finish_chunk()

        # Neighbours, so a passage can be read with the text around it.
        for index, chunk in enumerate(chunks):
            chunk["metadata"]["chunk_count"] = len(chunks)
            if index > 0:
                chunk["metadata"]["prev_chunk_id"] = chunks[index - 1]["metadata"]["chunk_id"]
            if index + 1 < len(chunks):
                chunk["metadata"]["next_chunk_id"] = chunks[index + 1]["metadata"]["chunk_id"]
        return chunks

    def _create_chunk_metadata(self, chunk_text: str, base_metadata: Dict[str, Any], chunk_index: int) -> Dict[str, Any]:
        """
        Create metadata for a text chunk
        
        Args:
            chunk_text: The chunk text
            base_metadata: Base metadata from document
            chunk_index: Index of this chunk in the document
            
        Returns:
            Metadata dictionary
        """
        metadata = base_metadata.copy() if base_metadata else {}
        
        # Add chunk-specific metadata
        metadata.update({
            "chunk_id": str(uuid.uuid4()),
            "chunk_index": chunk_index,
            "chunk_length": len(chunk_text),
            "word_count": len(chunk_text.split()),
            "processed_at": datetime.now().isoformat()
        })
        
        # Extract simple features
        metadata["has_numbers"] = bool(re.search(r'\d', chunk_text))
        metadata["has_emails"] = bool(re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', chunk_text))
        metadata["has_urls"] = bool(re.search(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', chunk_text))
        
        return metadata

    def process_document(self, file_path: str, file_id: str, filename: str) -> List[Dict[str, Any]]:
        """
        Full document processing pipeline
        
        Args:
            file_path: Path to document file
            file_id: Unique identifier for the document
            filename: Original filename
            
        Returns:
            List of processed chunks ready for embedding
        """
        try:
            # Step 1: Extract text based on file extension
            ext = Path(file_path).suffix.lower()
            if ext == '.pdf':
                raw_text = self.extract_text_from_pdf(file_path)
                file_type = "pdf"
            elif ext == '.docx':
                raw_text = self.extract_text_from_docx(file_path)
                file_type = "docx"
            elif ext == '.txt':
                raw_text = self.extract_text_from_txt(file_path)
                file_type = "txt"
            else:
                raise ValueError(f"Unsupported file format: {ext or file_path}")
            
            if not raw_text.strip():
                raise ValueError("No text could be extracted from the document")
            
            # Step 2: Clean text
            clean_text = self.clean_text(raw_text)
            
            # Step 3: Create base metadata
            base_metadata = {
                "file_id": file_id,
                "filename": filename,
                "file_path": file_path,
                "file_type": file_type,
                "total_characters": len(clean_text),
                "total_words": len(clean_text.split())
            }
            
            # Step 4: Chunk text with metadata
            chunks = self.chunk_text(clean_text, base_metadata)
            
            # Step 5: Validate chunks
            valid_chunks = []
            for chunk in chunks:
                if self._validate_chunk(chunk):
                    valid_chunks.append(chunk)
            
            return valid_chunks
            
        except Exception as e:
            raise Exception(f"Error processing document {filename}: {str(e)}")

    def _validate_chunk(self, chunk: Dict[str, Any]) -> bool:
        """
        Validate that a chunk meets quality criteria
        
        Args:
            chunk: Chunk dictionary
            
        Returns:
            True if chunk is valid
        """
        text = chunk.get("text", "")
        
        # Check minimum length
        if len(text.strip()) < 10:
            return False
        
        # Check minimum word count
        if len(text.split()) < 5:
            return False
        
        # Check that it's not just numbers or special characters
        if not re.search(r'[a-zA-Z]', text):
            return False
        
        return True

    def get_chunk_preview(self, chunk: Dict[str, Any], max_length: int = 100) -> str:
        """
        Get a preview of chunk text for debugging/display
        
        Args:
            chunk: Chunk dictionary
            max_length: Maximum length of preview
            
        Returns:
            Preview string
        """
        text = chunk.get("text", "")
        if len(text) <= max_length:
            return text
        return text[:max_length] + "..."

    def get_processing_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about processed chunks
        
        Args:
            chunks: List of processed chunks
            
        Returns:
            Statistics dictionary
        """
        if not chunks:
            return {"total_chunks": 0}
        
        word_counts = [chunk["metadata"]["word_count"] for chunk in chunks]
        char_counts = [chunk["metadata"]["chunk_length"] for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "avg_words_per_chunk": np.mean(word_counts),
            "min_words_per_chunk": min(word_counts),
            "max_words_per_chunk": max(word_counts),
            "avg_chars_per_chunk": np.mean(char_counts),
            "total_words": sum(word_counts),
            "total_characters": sum(char_counts)
        }




if __name__ == "__main__":
    processor = DocumentProcessor()

    file_path = f"uploads/mem.pdf"  # your test PDF
    file_id = str(uuid.uuid4())       # temporary ID for testing
    filename = "mem.pdf"

    chunks = processor.process_document(file_path, file_id, filename)

    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks[:3]): 
        print("\n")# preview first 3 chunks
        print(f"Chunk {i} preview:", processor.get_chunk_preview(chunk))
        print("Metadata:", chunk["metadata"])



def _column_regions(page, layout=None) -> list:
    """Split a page into regions read in order: full-width bands, and columns.

    Text extraction reads a printed line across the whole page, so a row of one table runs into
    the row of the table beside it ("$44,100 $120,100 $2,480.00 12% $44,100 $28,500 ..."), and
    text columns interleave line by line. Look for a vertical gutter; parts of the page that no
    word crosses it are read column by column, and bands that span it (a full-width table, box
    or heading) are read across. Many pages have both. Each column is then searched for a gutter
    of its own, so a page in three columns (or two columns beside a wide one) comes apart too.
    """
    # Print-shop marks sit outside the page box; they are not part of the layout.
    words = [
        w for w in page.extract_words(extra_attrs=["size"])
        if w["top"] >= 0 and w["bottom"] <= page.height
    ]
    boxes = _split_columns(
        words, (0, 0, page.width, page.height), depth=0,
        original_trailing_boxes=layout.original_trailing_boxes if layout is not None else None,
    )
    if layout is not None:
        layout.boxes.extend(boxes)
    return [_region(page, box) for box in boxes]


# A page is cut into at most this many levels of columns (two levels: up to four columns).
_MAX_COLUMN_DEPTH = 2


def _split_columns(words, box, depth, *, original_trailing_boxes=None) -> list:
    """The boxes of `box` in reading order, after cutting it at its best gutter, if it has one."""
    x0, top, x1, bottom = box
    inside = [
        w for w in words
        if x0 <= (w["x0"] + w["x1"]) / 2 < x1 and top <= (w["top"] + w["bottom"]) / 2 < bottom
    ]
    if len(inside) < 30 or depth > _MAX_COLUMN_DEPTH:
        return [box]
    best = None
    for step in range(0, 61):
        x = x0 + (x1 - x0) * (0.35 + 0.005 * step)
        segments = _column_segments(inside, x, top, bottom)
        if depth:
            # Inside a column, only a split between two columns of running text counts: the
            # columns of a table (a label, then its amounts) must stay side by side on each row.
            segments = [
                (kind if kind == "full" or _text_columns(inside, x, seg_top, seg_bottom) else "full",
                 seg_top, seg_bottom, n)
                for kind, seg_top, seg_bottom, n in segments
            ]
        in_columns = sum(n for kind, _, _, n in segments if kind == "columns")
        if best is None or in_columns > best[0]:
            best = (in_columns, x, segments)
    in_columns, x, segments = best
    # Each column segment has passed its own checks, so a short two-column passage above a
    # full-width worksheet still counts.
    if in_columns < max(40, len(inside) * 0.15):
        return [box]
    trailing_columns = _split_trailing_text_columns(inside, box, x, segments) if depth == 0 else []
    boxes = []
    for kind, seg_top, seg_bottom, _ in segments:
        if seg_bottom - seg_top < 1:
            continue
        # Keep the winning gutter for the rest of the page. In Transformer Table 2 it
        # separates each model label from its BLEU scores, so read that band across.
        if kind == "columns" and (depth or not _label_value_rows(inside, x, seg_top, seg_bottom)):
            boxes += _split_columns(words, (x0, seg_top, x, seg_bottom), depth + 1)
            boxes += _split_columns(words, (x, seg_top, x1, seg_bottom), depth + 1)
        else:
            boxes.append((x0, seg_top, x1, seg_bottom))
    if trailing_columns:
        trailing_top = segments[-3][1]
        if original_trailing_boxes is not None:
            original_trailing_boxes.extend(b for b in boxes if b[1] >= trailing_top)
        return [b for b in boxes if b[1] < trailing_top] + trailing_columns
    return boxes


def _split_trailing_text_columns(words, box, x, segments) -> list:
    # On Publication 501 page 12, the gutter from Table 5 cuts through the prose below it.
    # Recheck the trailing band when that gutter finds only a short split between spanning
    # lines. Require three columns of running text to keep worksheet rows together.
    if [kind for kind, _, _, _ in segments[-4:]] != ["columns", "full", "columns", "full"]:
        return []
    _, top, _, _ = segments[-3]
    _, split_top, split_bottom, _ = segments[-2]
    if any(_reads_as_text(side) for side in _column_sides(words, x, split_top, split_bottom)):
        return []

    x0, _, x1, bottom = box
    # Start at depth 1 so both cuts have to pass the existing prose check.
    boxes = _split_columns(words, (x0, top, x1, bottom), depth=1)
    leading, columns = boxes[:-3], boxes[-3:]
    if (len(columns) == 3
            and all(left == x0 and right == x1 for left, _, right, _ in leading)
            and all(col_top == columns[0][1] and col_bottom == columns[0][3]
                    for _, col_top, _, col_bottom in columns)):
        return boxes
    return []


_MARKER = re.compile(r"\[\[(P|T|H1|H2|H3):([^\]]*)\]\]")
# Heading level for the title of a set of tables ("STANDARD Withholding Rate Schedules"). It sits
# between the section headings above it ("Payroll Systems With Forms W-4 From 2020 or Later",
# "WEEKLY Payroll Period") and the labels of the tables inside it ("Married Filing Jointly").
SET_LEVEL = 3


def _apply_marker(state: Dict[str, Any], kind: str, value: str) -> None:
    if kind == "P":
        new_page = int(value) if value.isdigit() else state["page"]
        if new_page != state["page"]:
            # A set of tables is laid out on one page; the next page starts its own.
            state["set"] = state["group"] = None
        state["page"] = new_page
    elif kind == "T":
        state["title"] = value
    elif kind == "H1":
        state["h1"], state["h2"], state["set"], state["group"] = value, None, None, None
    elif kind == "H3":
        state["set"], state["group"] = value, None
    elif value and state.get("set"):
        state["group"] = value  # a table's label inside the set
    elif value:
        state["h2"] = value


_NUMERIC_TOKEN = re.compile(r"^[$(]?[\d.,%/$-]*\d[\d.,%)$-]*$")
# Word pieces a subword tokenizer makes: a run of letters, a run of digits, or one symbol.
_TOKEN_PIECE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]")


def _content_type(body: str) -> str:
    """"table" when most words are amounts or figures, "text" when few are, else "mixed"."""
    words = body.split()
    if not words:
        return "text"
    share = sum(1 for word in words if _NUMERIC_TOKEN.match(word)) / len(words)
    return "table" if share >= 0.4 else "text" if share < 0.15 else "mixed"


def _token_estimate(text: str) -> int:
    """About the number of tokens a BERT-style tokenizer (bge) makes: long words split once
    more, and every digit run and symbol is its own piece."""
    return sum(1 + len(piece) // 8 if piece.isalpha() else 1 for piece in _TOKEN_PIECE.findall(text))


def _structure_metadata(state: Dict[str, Any], later: List[str], pages: set, body: str, text: str) -> Dict[str, Any]:
    """Where a chunk sits in its document and what it holds, as separate payload fields."""
    meta: Dict[str, Any] = {
        "content_type": _content_type(body),
        "token_estimate": _token_estimate(text),
    }
    for key, field in (("title", "doc_title"), ("h1", "chapter"), ("h2", "section"),
                       ("set", "table_set"), ("group", "table_label")):
        if state.get(key):
            meta[field] = state[key]
    sections = [name for name in [_most_specific(state)] + list(later) if name]
    if sections:
        meta["sections"] = sections
    known = sorted(page for page in pages | {state.get("page")} if page is not None)
    if known:
        # "page" stays the first page: citations and the document viewer read it.
        meta["page"] = meta["page_start"] = state.get("page") if state.get("page") is not None else known[0]
        meta["page_end"] = known[-1]
        meta["pages"] = known
    return meta


def _most_specific(state: Dict[str, Any]) -> Optional[str]:
    for key in ("group", "set", "h2", "h1"):
        if state.get(key):
            return state[key]
    return None


def _section_header(state: Dict[str, Any], later: Optional[List[str]] = None) -> str:
    """"Title > Section > Sub-section", plus "; Next section" for each section that begins
    later in the same chunk."""
    title = state.get("title")
    dated_title = re.fullmatch(r"(.+), [A-Za-z]+ \d{1,2}, \d{4}", title) if title else None

    def display_name(name):
        if title and name:
            # The Fed's printed title omits the date in its PDF title. BERT's appendix
            # quotes the whole paper title, which the path already carries.
            if dated_title and name == dated_title[1]:
                return title
            if name == f'Appendix for "{title}"':
                return "Appendix"
        return name

    parts: List[str] = [title] if title else []
    for key in ("h1", "h2", "set", "group"):
        part = display_name(state.get(key))
        if part and part not in parts:
            parts.append(part)
    extra = list(dict.fromkeys(display_name(name) for name in (later or [])))
    extra = [name for name in extra if name not in parts]
    tail = "; " + "; ".join(extra) if extra else ""
    # The most specific parts come last; when the line is long, drop from the front.
    while len(parts) > 1 and len(" > ".join(parts) + tail) > 240:
        parts.pop(0)
    return " > ".join(parts) + tail


def _pdf_title(pdf) -> str:
    """The document's title: from the PDF's metadata when it is a real title, else the line
    in the largest type on the first page."""
    meta = pdf.metadata or {}
    title = str(meta.get("Title") or "").strip()
    if title and not re.search(r"(?i)untitled|microsoft|\.(docx?|pdf|indd)$", title):
        subject = str(meta.get("Subject") or "").strip()
        if subject and len(subject) <= 80 and subject.lower() not in title.lower():
            title = f"{title}: {subject}"
        return title[:150]
    for page in pdf.pages[:2]:
        lines = [
            line for line in page.extract_text_lines(return_chars=True)
            if sum(c["text"].isalpha() for c in line["chars"]) >= 3
        ]
        if lines:
            sizes = [statistics.mean(c["size"] for c in line["chars"]) for line in lines]
            index = max(range(len(lines)), key=sizes.__getitem__)
            biggest = lines[index]
            title_lines = [biggest["text"].strip()]
            center = (biggest["x0"] + biggest["x1"]) / 2
            bottom = biggest["bottom"]
            # BERT's largest line ends in "Transformers for". The next centered line
            # in the same size completes the title that is also seen by the heading pass.
            for line, size in zip(lines[index + 1:], sizes[index + 1:]):
                if (not 0 <= line["top"] - bottom <= 4
                        or abs(size - sizes[index]) > sizes[index] * 0.02
                        or abs((line["x0"] + line["x1"]) / 2 - center) > 5):
                    break
                title_lines.append(line["text"].strip())
                bottom = line["bottom"]
            return " ".join(title_lines)[:150]
    return ""


def _page_lines(page, layout=None) -> list:
    """The page's lines in reading order as (text, heading_level, edge_key).

    heading_level is 1 for lines in a larger font than the body, 2 for bold body-size lines,
    0 otherwise; consecutive heading lines (a title on two lines) are joined. edge_key is set
    for lines at the very top or bottom of the page, to spot running heads and footers.
    """
    chars = [c for c in page.chars if c["text"].strip()]
    if not chars:
        return []
    body = statistics.median(c["size"] for c in chars)
    region_layout = layout if layout is not None else _PageLayout()
    figures = None
    body_font = None
    entries = []
    caption = None
    caption_is_table = False
    lines_after_caption = 0
    regions = _column_regions(page, region_layout)
    # Keep heading detection on the original lines in a repaired band. Separating Publication
    # 501 page 12's prose exposes "Qualifying Child" as a standalone line in the middle column.
    original_boxes = region_layout.original_trailing_boxes
    trailing_top = original_boxes[0][1] if original_boxes else float("inf")
    original_lines = {
        (line["top"], line["text"].strip())
        for box in original_boxes
        for line in _region(page, box).extract_text_lines(x_tolerance=1.5, y_tolerance=3, return_chars=False)
    }
    for region in regions:
        for line in region.extract_text_lines(x_tolerance=1.5, y_tolerance=3, return_chars=True):
            text = line["text"].strip()
            if not text:
                continue
            level = _heading_level(line, body)
            if level and line["top"] >= trailing_top and (line["top"], text) not in original_lines:
                level = 0
            if caption is not None:
                lines_after_caption += 1
                gap = line["top"] - caption["bottom"]
                if lines_after_caption == 1 and _continues_caption(caption, line, text, gap):
                    caption["text"] += " " + text
                    caption["bottom"] = line["bottom"]
                    lines_after_caption = 0
                    continue
                if caption_is_table and level == 1 and _is_table_column_header(caption, line, text, gap):
                    level = 0
                if not caption_is_table or lines_after_caption >= 8 or level == 1:
                    caption = None
            figure_label = False
            if level and not _NUMBERED_CAPTION.match(text):
                if figures is None:
                    figures = _find_figures(page, region_layout.boxes)
                    if figures:
                        body_font = _line_font_family(chars)
                figure_label = bool(figures and _is_figure_heading(line, figures, body_font))
                if figure_label:
                    level = 0
            numbered = level and _NUMBERED_SECTION.match(text)
            prev = entries[-1] if entries else None
            close = prev and line["top"] - prev["bottom"] < (line["bottom"] - line["top"]) + 2
            # A heading that stops on a little word carries on in the next bold line, however
            # short ("Child must be younger than you or your" / "spouse").
            carries_on = (close and prev["level"] and _is_open_ended(prev["text"])
                          and len(text.split()) <= 6 and _bold_share(line) >= 0.8)
            # A diagram label beside a real heading ("Attention Visualizations") stays in
            # the searchable text without becoming part of that heading.
            if close and prev["level"] and not numbered and not figure_label and (level == prev["level"] or carries_on):
                prev["text"] += " " + text
                prev["bottom"] = line["bottom"]
                continue
            entry = {"text": text, "level": level, "top": line["top"], "bottom": line["bottom"],
                     "x0": line["x0"], "x1": line["x1"]}
            entries.append(entry)
            if (level == 2 and _NUMBERED_TABLE_TITLE.match(text)) or _NUMBERED_FIGURE_TITLE.match(text):
                caption, lines_after_caption = entry, 0
                caption_is_table = level == 2 and bool(_NUMBERED_TABLE_TITLE.match(text))
        entries.append(None)  # blank line between regions

    # Still open-ended once its lines are joined, a bold line is the start of a wrapped table
    # column header ("If the Adjusted Annual Wage Amount on" / "Worksheet 1A is:"), not a title.
    for entry in entries:
        if entry is not None and entry["level"] and _is_open_ended(entry["text"]):
            entry["level"] = 0

    run: list = []
    for entry in entries + [None]:
        if (entry is not None and entry["level"] == 2
                and not (_TABLE_TITLE.match(entry["text"]) or _NUMBERED_SECTION.match(entry["text"]))):
            run.append(entry)
            continue
        if len(run) >= 3:
            for item in run:
                item["level"] = 0
        run = []
    # Bold lines just under a table's title are its column or row headers, not new sections.
    since_title = None
    for entry in entries:
        if entry is None:
            continue
        if entry["level"] and _TABLE_TITLE.match(entry["text"]):
            since_title = 0
            continue
        if since_title is not None:
            since_title += 1
            if since_title <= 8 and entry["level"] == 2 and not _NUMBERED_SECTION.match(entry["text"]):
                entry["level"] = 0
            elif since_title > 8 or entry["level"] == 1:
                since_title = None

    lines = []
    region_index = 0
    if layout is not None:
        layout.positions.extend([] for _ in layout.boxes)
    for entry in entries:
        if layout is not None:
            top = float("inf") if entry is None else entry["top"]
            layout.positions[region_index].append((top, len(lines)))
        if entry is None:
            region_index += 1
            if lines and lines[-1][0]:
                lines.append(("", 0, None))
            continue
        level = entry["level"]
        if level and len(entry["text"].split()) > 16 and not _NUMBERED_TABLE_TITLE.match(entry["text"]):
            level = 0  # a block of bold table column headers, not a heading
        at_edge = entry["top"] < page.height * 0.08 or entry["bottom"] > page.height * 0.92
        key = (re.sub(r"[\W\d_]+", " ", entry["text"].lower()).strip() or "#") if at_edge else None
        lines.append((entry["text"], level, key))
    return lines


_TABLE_TITLE = re.compile(r"(?:Table|Worksheet|Figure|Exhibit|Chart)\s+[\dA-Z]{1,3}[.:]?\s+[A-Z]")
_NUMBERED_TABLE_TITLE = re.compile(r"Table\s+\d+[a-z]?[.:]\s+[A-Z]")
_NUMBERED_FIGURE_TITLE = re.compile(r"(?:Figure|Fig\.|Chart)\s+\d+(?:[a-z]|\.[A-Z])?[.:]\s+[A-Z]")
_TABLE_SET = re.compile(r"\b(?:Schedules|Tables)$", re.IGNORECASE)
_NUMBERED_SECTION = re.compile(r"^([1-9]\d{0,2}(?:\.\d{1,3})*)\.?\s+(?=[A-Z])")
_TRAILING_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "if", "in", "is", "of", "on", "or",
    "than", "that", "the", "to", "which", "with", "your",
}


def _is_open_ended(text: str) -> bool:
    """True when a line stops mid-phrase: on a little word ("…Amount on") or a colon."""
    text = text.strip()
    if not text:
        return False
    last = re.sub(r"\W", "", text.split()[-1]).lower()
    return text.endswith(":") or last in _TRAILING_FUNCTION_WORDS


def _continues_caption(title, line, text, gap) -> bool:
    # A wrapped clause or units line can use a different heading level from the caption.
    return (0 <= gap <= 5
            and (text[0].islower() or (text.startswith("(") and text.endswith(")")))
            and (abs(title["x0"] - line["x0"]) <= 8
                 or abs(title["x0"] + title["x1"] - line["x0"] - line["x1"]) <= 10))


def _is_table_column_header(title, line, text, gap) -> bool:
    # A row like "Variable   2024   2025" has column-sized gaps even in display type.
    height = line["bottom"] - line["top"]
    if not (0 <= gap <= 4 * height and line["x0"] < title["x1"] and line["x1"] > title["x0"]):
        return False
    chars = line["chars"]
    return (sum(bool(_NUMERIC_TOKEN.fullmatch(word)) for word in text.split()) >= 2
            and any(right["x0"] - left["x1"] >= height for left, right in zip(chars, chars[1:])))


def _bold_share(line) -> float:
    letters = [c for c in line["chars"] if c["text"].isalpha()]
    if not letters:
        return 0.0
    return sum(any(k in c["fontname"] for k in ("Bold", "Black", "Heavy")) for c in letters) / len(letters)


def _line_font_family(chars) -> Optional[str]:
    families = [c["fontname"].rsplit("+", 1)[-1].split("-", 1)[0]
                for c in chars if c["text"].isalpha() and c.get("upright", True)]
    return statistics.mode(families) if families else None


def _is_figure_heading(line, figures, body_font) -> bool:
    x0, top, x1, bottom = _bounds(line)
    width = x1 - x0
    area = width * (bottom - top)
    for box, _ in figures:
        if area and _overlap_area((x0, top, x1, bottom), box) >= 0.5 * area:
            return True  # BERT's "MNLI NER SQuAD" sits inside the drawing.
        # An attention panel's "Input-Input Layer5" sits just above the first marks.
        # The actual page heading nearby uses the same type family as the paper.
        if (top < box[1] and abs(bottom - box[1]) <= 3
                and min(x1, box[2]) - max(x0, box[0]) >= 0.5 * width
                and _line_font_family(line["chars"]) != body_font):
            return True
    return False


def _heading_level(line, body_size: float) -> int:
    chars = [c for c in line["chars"] if c["text"].strip()]
    letters = [c for c in chars if c["text"].isalpha()]
    text = line["text"].strip()
    words = text.split()
    if len(letters) < 3 or len(letters) < 0.5 * len(chars) or len(words) > 20:
        return 0
    bold = sum(any(k in c["fontname"] for k in ("Bold", "Black", "Heavy")) for c in letters)
    large = sum(c["size"] >= body_size * 1.15 for c in letters)
    # A table's title names what the table holds; it starts a section of its own.
    if _TABLE_TITLE.match(text) and max(bold, large) >= 0.6 * len(letters):
        return 2
    # "Example 2—Child younger than your spouse" labels an example inside a section.
    if re.match(r"(?i)(?:example|exception|note|caution|tip)\b", text):
        return 0
    if len(words) > 14:
        return 0
    # "3. Deep Residual Learning" is a section, and "3.1. Residual Learning" a subsection.
    # TeX's Nimbus Roman calls its bold face "Medi", even at body size as in BERT.
    section = _NUMBERED_SECTION.match(text)
    if section:
        name = text[section.end():]
        subsection = "." in section[1]
        # Main paper headings are slightly larger than body type. Publication 15-T also
        # numbers its body-size contents entries and much larger display titles.
        min_size = body_size * (0.95 if subsection else 1.05)
        strong = sum(
            min_size <= c["size"] <= body_size * 1.30
            and (any(k in c["fontname"] for k in ("Bold", "Black", "Heavy"))
                 or c["fontname"].endswith("-Medi"))
            for c in letters
        )
        if strong >= 0.8 * len(letters) and name[-1] not in ".,;:-" and ". " not in name:
            return 2 if subsection else 1
    # Sentences and run-in heads ("Foreign students' place of residence. For-") are body text.
    if text[-1] in ".,;:-" or ". " in text:
        return 0
    if large >= 0.8 * len(letters):
        return 1
    if bold < 0.8 * len(letters) or len(words) < 2:
        return 0
    # A title naming a set of schedules or tables ("STANDARD Withholding Rate Schedules") holds
    # several tables whose own labels ("Single or Married Filing Separately") sit under it.
    return SET_LEVEL if _TABLE_SET.search(text) else 2


def _marker_text(text: str) -> str:
    """Heading text safe inside a [[H:...]] marker (no brackets, no sentence breaks)."""
    caption = _NUMBERED_TABLE_TITLE.match(text) or _NUMBERED_FIGURE_TITLE.match(text)
    if caption:
        text = text.replace("’", "'").replace("–", "-")
    text = re.sub(r"[\[\]]", "", text)
    section = _NUMBERED_SECTION.match(text)
    start = section.end() if section else 0
    text = text[:start] + re.sub(r"[.!?]+\s+", " ", text[start:]).rstrip(" .")
    return text[:240 if caption else 120]


def _gutter_crossings(line_words, x) -> int:
    """Words across gutter x, counting a line that runs over it with a normal word gap as one."""
    crossing = sum(1 for w in line_words if w["x0"] < x < w["x1"])
    left = [w["x1"] for w in line_words if w["x1"] <= x]
    right = [w["x0"] for w in line_words if w["x0"] >= x]
    if not crossing and left and right and min(right) - max(left) < 8:
        crossing = 1  # text columns are at least a gutter apart; a word space is not a gutter
    return crossing


def _line_coverage(lines, x, margins, side) -> float:
    """Average share of its side's width that each line's words span, on one side of gutter x."""
    lo, hi = (margins[0], x) if side == "left" else (x, margins[1])
    if hi - lo <= 0:
        return 0.0
    spans = []
    for _, _, line_words in lines:
        own = [w for w in line_words if (w["x1"] <= x if side == "left" else w["x0"] >= x)]
        if own:
            spans.append((max(w["x1"] for w in own) - min(w["x0"] for w in own)) / (hi - lo))
    return sum(spans) / len(spans) if spans else 0.0


def _region(page, bbox):
    """The characters whose centre lies in bbox. page.crop keeps every character that touches
    the box, so a character on a boundary would be read twice."""
    x0, top, x1, bottom = bbox

    def inside(obj):
        if obj.get("object_type") != "char":
            return False
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return x0 <= cx < x1 and top <= cy < bottom

    return page.filter(inside)


def _word_line_counts(words) -> list:
    lines = []
    for top in sorted(w["top"] for w in words):
        if lines and top - lines[-1][0] <= 3:
            lines[-1][1] += 1
        else:
            lines.append([top, 1])
    return lines


def _reads_as_text(words) -> bool:
    """Running text: many lines of several words, mostly words rather than numbers. A table with
    wordy column headers ("IF the tax required to be withheld..." / "THEN the annual tax...")
    has a few such lines, then short rows."""
    if not words:
        return False
    lines = _word_line_counts(words)
    wordy = sum(1 for w in words if re.fullmatch(r"[^\W\d_]{2,}[^\w]*", w["text"]))
    return (len(lines) >= 10 and statistics.median(n for _, n in lines) >= 4
            and wordy >= 0.6 * len(words))


def _column_sides(words, x, top, bottom):
    band = [w for w in words if top <= (w["top"] + w["bottom"]) / 2 < bottom]
    return [w for w in band if w["x1"] <= x], [w for w in band if w["x0"] >= x]


def _text_columns(words, x, top, bottom) -> bool:
    left, right = _column_sides(words, x, top, bottom)
    return _reads_as_text(left) and _reads_as_text(right)


def _label_value_rows(words, x, top, bottom) -> bool:
    left, right = _column_sides(words, x, top, bottom)
    if not left or not right:
        return False
    # A label column is mostly words and its values are mostly numbers. Both sides of
    # Publication 15-T's paired withholding tables contain amounts, so keep those split.
    left_numeric = sum(bool(_NUMERIC_TOKEN.fullmatch(w["text"])) for w in left) / len(left)
    right_numeric = sum(bool(_NUMERIC_TOKEN.fullmatch(w["text"])) for w in right) / len(right)
    if left_numeric > 0.20 or right_numeric < 0.55 or _reads_as_text(left) or _reads_as_text(right):
        return False
    left_lines, right_lines = _word_line_counts(left), _word_line_counts(right)
    # The labels and values must share rows. Publication 501 page 25 has text beside
    # amounts, but only a third of the left-hand lines line up across the gutter.
    aligned = sum(any(abs(y - other) <= 3 for other, _ in right_lines) for y, _ in left_lines)
    return aligned >= 0.80 * len(left_lines)


def _column_segments(words, x, area_top, area_bottom):
    """Cut an area at gutter x into vertical segments: ("columns" | "full", top, bottom, words)."""
    margins = (min(w["x0"] for w in words), max(w["x1"] for w in words))
    body_size = statistics.median(w.get("size", 0) for w in words)
    lines = []  # [top, bottom, words]
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]) <= 3:
            lines[-1][1] = max(lines[-1][1], w["bottom"])
            lines[-1][2].append(w)
        else:
            lines.append([w["top"], w["bottom"], [w]])
    crossings = [_gutter_crossings(line[2], x) for line in lines]

    # A line with a word across the gutter spans the page (a heading, a full-width table row or
    # box) and is read across; cropping there would cut the word in two.
    spans = [c > 0 for c in crossings]

    groups = []  # [is_span, first_line, last_line]
    for idx, span in enumerate(spans):
        if groups and groups[-1][0] == span:
            groups[-1][2] = idx
        else:
            groups.append([span, idx, idx])

    segments = []
    for g, (span, first, last) in enumerate(groups):
        top = area_top if g == 0 else (lines[groups[g - 1][2]][1] + lines[first][0]) / 2
        bottom = area_bottom if g == len(groups) - 1 else (lines[last][1] + lines[groups[g + 1][1]][0]) / 2
        # Words printed past the edge.
        top = min(max(top, area_top), area_bottom)
        bottom = min(max(bottom, area_top), area_bottom)
        group_words = [w for line in lines[first:last + 1] for w in line[2]]
        kind = "full"
        if not span:
            left = sum(1 for w in group_words if w["x1"] <= x)
            right = sum(1 for w in group_words if w["x0"] >= x)
            # A few lines side by side are usually form fields, not columns of text.
            if last - first + 1 >= 4 and min(left, right) >= max(5, 0.15 * len(group_words)):
                kind = "columns"
                # Text columns fill their side line after line. A table whose gap happens to sit
                # on the gutter ("Head of household ... 23,625") leaves short stubs on one side:
                # read it across, row by row, so each label stays with its amount.
                # A section title set down one side in large type also has short lines; that is
                # a side heading beside text, so it stays a column.
                for side in ("left", "right"):
                    side_words = [w for w in group_words if (w["x1"] <= x if side == "left" else w["x0"] >= x)]
                    side_heading = statistics.median(w.get("size", 0) for w in side_words) >= body_size * 1.15
                    if not side_heading and _line_coverage(lines[first:last + 1], x, margins, side) < 0.35:
                        kind = "full"
        if segments and segments[-1][0] == kind == "full":
            segments[-1] = ("full", segments[-1][1], bottom, segments[-1][3] + len(group_words))
        else:
            segments.append((kind, top, bottom, len(group_words)))
    return segments


_Box = tuple[float, float, float, float]


@dataclass
class _PageLayout:
    boxes: list[_Box] = field(default_factory=list)
    positions: list[list[tuple[float, int]]] = field(default_factory=list)
    original_trailing_boxes: list[_Box] = field(default_factory=list)


@dataclass(frozen=True)
class _Caption:
    box: _Box
    text: str
    is_table: bool


_NUMBERED_CAPTION = re.compile(r"^(Figure|Fig\.|Chart|Table)\s+\d+[a-z]?\b(?!\))", re.IGNORECASE)
_FIGURE_PROMPT = (
    "Describe this figure for search in one factual paragraph. Start with the figure type and title. "
    "Copy every readable text label exactly, including axis titles, units, tick labels when few, "
    "legend entries, and the labels on diagram nodes, inputs, and outputs. Report the numbers "
    "printed in the figure and describe the main trend, comparison, or structure. For diagrams, "
    "follow the arrowheads from inputs to outputs, including when arrows point up the page. "
    "List unclear connections as component labels without assigning an order. Cover each panel. "
    "Omit unreadable details, do not speculate or infer exact unprinted values, and output only "
    "the description with no preamble."
)


def _figure_setting(name, default, *, minimum):
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        logger.warning("Invalid %s setting, using the default", name)
        return default


def _bounds(obj) -> _Box:
    return obj["x0"], obj["top"], obj["x1"], obj["bottom"]


def _union_box(a: _Box, b: _Box) -> _Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _box_size(box: _Box) -> tuple[float, float]:
    return box[2] - box[0], box[3] - box[1]


def _overlap_area(a: _Box, b: _Box) -> float:
    return (max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1])))


def _boxes_touch(a: _Box, b: _Box, gap: float) -> bool:
    return (max(a[0], b[0]) <= min(a[2], b[2]) + gap
            and max(a[1], b[1]) <= min(a[3], b[3]) + gap)


def _merge_boxes(boxes, *, gap=0) -> list[_Box]:
    merged = []
    for box in sorted(set(boxes)):
        index = 0
        while index < len(merged):
            if _boxes_touch(box, merged[index], gap):
                box = _union_box(box, merged.pop(index))
                index = 0  # The union can reach a previously disjoint box.
            else:
                index += 1
        merged.append(box)
    return merged


def _numbered_captions(page, column_boxes) -> list[_Caption]:
    captions = []
    for box in column_boxes:
        lines = _region(page, box).extract_text_lines(x_tolerance=1.5, y_tolerance=3, return_chars=True)
        for index, line in enumerate(lines):
            text = line["text"].strip()
            match = _NUMBERED_CAPTION.match(text)
            if not match:
                continue
            first_box = caption_box = _bounds(line)
            for continuation in lines[index + 1:]:
                next_box = _bounds(continuation)
                if (not 0 <= next_box[1] - caption_box[3] <= 5
                        or abs(next_box[0] - first_box[0]) > 8
                        or abs(_box_size(next_box)[1] - _box_size(first_box)[1]) > 2
                        or _NUMBERED_CAPTION.match(continuation["text"].strip())):
                    break
                caption_box = _union_box(caption_box, next_box)
                text += " " + continuation["text"].strip()
            captions.append(_Caption(caption_box, text, match[1].lower() == "table"))
    return captions


def _caption_distance(box, caption, max_gap):
    left, top, right, bottom = caption.box
    if min(box[2], right) > max(box[0], left):
        gap = max(top - box[3], box[1] - bottom)
        if -30 <= gap <= max_gap:
            return abs(gap)
    return float("inf")


def _nearby_caption(box, captions, max_gap):
    nearest = None
    best_distance = float("inf")
    for caption in captions:
        distance = _caption_distance(box, caption, max_gap)
        if distance < best_distance:
            nearest, best_distance = caption, distance
    return nearest


def _group_panels(candidates, captions) -> list[_Box]:
    # Panels under a shared caption can be smaller than the thresholds individually.
    panels = {}
    boxes = []
    for box in candidates:
        caption = _nearby_caption(box, captions, max_gap=60)
        if caption is not None and not caption.is_table:
            panels[caption] = _union_box(panels.get(caption, box), box)
        else:
            boxes.append(box)
    return boxes + list(panels.values())


def _vector_figures(page, graphics) -> list[_Box]:
    marks = []
    for graphic in graphics:
        box = _bounds(graphic)
        width, height = _box_size(box)
        if (width >= page.width * 0.75 and height <= 4
                or height >= page.height * 0.75 and width <= 4):
            continue
        marks.append(box)
    outlines = {_bounds(rect) for rect in page.rects if not rect.get("fill")}
    boxes = []
    for box in _merge_boxes(marks, gap=8):
        if min(_box_size(box)) < 35:
            continue
        if box in outlines and not any(mark != box and _boxes_touch(box, mark, 8) for mark in marks):
            continue  # An isolated rectangle stroke is a border rather than a drawing.
        boxes.append(box)
    return boxes


def _find_figures(page, column_boxes):
    """Find up to six figure boxes and their captions in page coordinates."""
    images = [_bounds(image) for image in page.images if min(_box_size(_bounds(image))) >= 60]
    vectors = _vector_figures(page, page.curves + page.rects + page.lines)
    if not images and not vectors:
        return []

    captions = _numbered_captions(page, column_boxes)
    min_area = page.width * page.height * 0.02
    images = [
        box for box in _group_panels(_merge_boxes(images), captions)
        if _overlap_area(box, box) >= min_area
    ]
    vectors = [box for box in _group_panels(vectors, captions) if min(_box_size(box)) >= 60]
    candidates = _merge_boxes(images + vectors)
    if not candidates:
        return []

    # PDF strokes can form apparent grids inside plots and diagrams. Confirm a grid using
    # a numbered table caption or populated rows when there is no figure caption nearby.
    tables = page.find_tables()
    labelled_tables = set()
    for caption in captions:
        if caption.is_table and tables:
            closest = min(tables, key=lambda table: _caption_distance(table.bbox, caption, 30))
            if _caption_distance(closest.bbox, caption, 30) != float("inf"):
                labelled_tables.add(closest.bbox)
    words = [_bounds(word) for word in page.extract_words()]
    figures = []
    for box in sorted(candidates, key=lambda b: (b[1], b[0])):
        # A chart title or legend can sit in the gap between the caption and the drawing.
        caption = _nearby_caption(box, captions, max_gap=45)
        if caption is not None and caption.is_table:
            continue
        if _overlap_area(box, page.bbox) >= page.width * page.height * 0.80:
            continue
        # Dense text on its own is weaker evidence when a figure caption is present.
        max_word_coverage = 0.25 if caption is None else 0.45
        word_area = sum(_overlap_area(box, word) for word in words)
        if word_area >= _overlap_area(box, box) * max_word_coverage:
            continue
        if any(_overlap_area(box, table.bbox) and (
            table.bbox in labelled_tables or (caption is None and _has_table_rows(table))
        ) for table in tables):
            continue
        if caption is None and _has_form_rules(page, box):
            continue
        figures.append((box, caption))
        if len(figures) == 6:
            break
    return figures


def _has_table_rows(table) -> bool:
    rows = table.extract()
    return sum(sum(bool(cell and cell.strip()) for cell in row) >= 2 for row in rows) >= 2


def _has_form_rules(page, box) -> bool:
    """Recognize narrow columns of ruled answer fields, including empty cells."""
    left, top, right, bottom = box
    width, height = _box_size(box)
    if width > 0.60 * height:
        return False
    rows = sorted(edge["top"] for edge in page.horizontal_edges
                  if top <= edge["top"] <= bottom
                  and min(right, edge["x1"]) - max(left, edge["x0"]) >= 0.80 * width)
    # Cell borders and inset answer lines can draw the same divider twice.
    distinct = 0
    last = float("-inf")
    for row in rows:
        if row - last > 2:
            distinct += 1
            last = row
            if distinct == 4:
                return True
    return False


def _figure_crop(page, box, caption):
    crop = _union_box(box, caption.box) if caption else box
    padded = (crop[0] - 6, crop[1] - 6, crop[2] + 6, crop[3] + 6)
    # Printed titles or axis labels sometimes straddle the padding. Keep those words whole.
    for word in page.extract_words():
        word_box = _bounds(word)
        if _overlap_area(padded, word_box):
            crop = _union_box(crop, word_box)
    left, top, right, bottom = page.bbox
    return (max(left, crop[0] - 6), max(top, crop[1] - 6),
            min(right, crop[2] + 6), min(bottom, crop[3] + 6))


def _queue_figures(page, layout, executor, budget):
    try:
        figures = _find_figures(page, layout.boxes)[:budget]
    except Exception as error:
        logger.warning("Figure detection failed on page %s (%s)", page.page_number, type(error).__name__)
        return [], 0

    jobs = []
    for box, caption in figures:
        try:
            region = max(range(len(layout.boxes)), key=lambda i: _overlap_area(box, layout.boxes[i]))
            position = next(index for top, index in layout.positions[region] if top >= box[1])
            # Render on the extraction thread. Only the HTTP calls run concurrently.
            image = _vision_image(page.crop(_figure_crop(page, box, caption)))
            jobs.append((position, executor.submit(_describe_figure, image, caption, page.page_number)))
        except Exception as error:
            logger.warning("Figure crop failed on page %s (%s)", page.page_number, type(error).__name__)
    return jobs, len(figures)


def _describe_figure(image, caption, page_number) -> str:
    try:
        description = " ".join(_vision_request(image, _FIGURE_PROMPT, max_tokens=700).split())
        if description:
            text = (caption.text + " " if caption else "") + description
            return "[Figure] " + text.replace("[[", "[").replace("]]", "]")
        logger.warning("Vision returned no figure description on page %s", page_number)
    except Exception as error:
        logger.warning("Figure description failed on page %s (%s)", page_number, type(error).__name__)
    return ""


def _insert_figures(lines, jobs):
    output = []
    previous = 0
    for position, job in sorted(jobs, key=lambda item: item[0]):
        description = job.result()
        if description:
            output.extend(lines[previous:position])
            output.append((description, 0, None))
            previous = position
    output.extend(lines[previous:])
    return output


_OCR_PROMPT = (
    "Transcribe all text on this page exactly. Write tables as Markdown tables with their titles and "
    "column headers, and copy every number exactly as printed. Do not summarise or add anything. "
    "Output only the transcription."
)


def _ocr_page(page) -> str:
    """Read a scanned or image-only page with a Cloudflare Workers AI vision model.

    Off unless Cloudflare credentials are set; VISION_OCR=false turns it off. Vision models can
    misread digits, so this is used only where a page has no text layer at all.
    """
    if os.getenv("VISION_OCR", "true").lower() == "false" or not _vision_credentials():
        return ""
    try:
        return _vision_request(_vision_image(page), _OCR_PROMPT, max_tokens=3000)
    except Exception as error:
        logger.warning("Vision OCR failed for a page (%s)", type(error).__name__)
        return ""


def _vision_credentials():
    return cf_accounts.has_credentials()


def _vision_image(page) -> bytes:
    image = page.to_image(resolution=150).original.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def _vision_request(image: bytes, prompt: str, *, max_tokens: int) -> str:
    if not _vision_credentials():
        return ""
    model = os.getenv("VISION_MODEL", "@cf/mistralai/mistral-small-3.1-24b-instruct")
    # Re-indexing a document asks about the same images again; each answer costs quota.
    key = vision_cache.cache_key(image, model, f"{prompt}\n{max_tokens}")
    cached = vision_cache.get(key)
    if cached:
        return cached
    data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    response = cf_accounts.run(
        model,
        {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            "max_tokens": max_tokens,
        },
        timeout=180,
    )
    response.raise_for_status()
    result = response.json().get("result") or {}
    text = (result.get("response") or "").strip() if isinstance(result, dict) else ""
    vision_cache.put(key, text, model)
    return text
