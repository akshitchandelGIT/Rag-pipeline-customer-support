"""PDF preflight validation, layout-aware prose segmentation, and table extraction.

Stage 2 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§6, §6A)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-05..FR-07, §7.1)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
import math
from pathlib import Path
import re
import statistics
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError
from pdfminer.pdfparser import PDFSyntaxError
from pdfminer.pdftypes import PDFException
import pypdf
from pypdf.errors import (
    EmptyFileError,
    FileNotDecryptedError,
    PdfReadError,
    PdfStreamError,
)

from src.rag.ingestion.exceptions import (
    CorruptPdfError,
    EmptyPdfError,
    EncryptedPdfError,
    IngestionValidationError,
    PdfLimitError,
    ScannedPdfError,
)
from src.rag.ingestion.models import (
    ExtractedPdfDocument,
    ExtractedPdfPage,
    ExtractedProseBlock,
    ExtractedTable,
    IngestionConfig,
)

_PDF_MAGIC = b"%PDF-"
_CID_BULLET_PATTERN = re.compile(r"\(cid:127\)")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]{2,}")
_RUNNING_PAGE_CUE_PATTERN = re.compile(r"(?:^|\b)page\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
_EXPLICIT_TABLE_CAPTION_PATTERN = re.compile(
    r"^(?:table|tbl\.?)\s+\d+(?:\.\d+)?(?:\s*[:.\-–—]|\s+)",
    re.IGNORECASE,
)
_NUMBERED_HEADING_PATTERN = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S+")
_NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?:[$€£¥%])|(?:\b\d+(?:[.,]\d+)*(?:\s*(?:%|ms|s|hr|hrs|hour|hours|day|days|kb|mb|gb|mib|gib|units?))\b)|(?:^-?\d+(?:[.,]\d+)?$)",
    re.IGNORECASE,
)

_BORDERED_TABLE_SETTINGS: Dict[str, Any] = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 4,
    "join_tolerance": 4,
}
_BORDERLESS_TABLE_SETTINGS: Dict[str, Any] = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "min_words_vertical": 2,
    "min_words_horizontal": 2,
}


def has_pdf_magic_bytes(header_bytes: bytes) -> bool:
    """Return True if '%PDF-' signature appears within the first 1024 bytes."""
    if not isinstance(header_bytes, (bytes, bytearray)):
        return False
    return _PDF_MAGIC in bytes(header_bytes[:1024])


def validate_pdf_magic_bytes(header_bytes: bytes) -> None:#checks whether the file looks like a valid PDF
    """Validate non-empty bytes and '%PDF-' header within first 1024 bytes."""
    if not isinstance(header_bytes, (bytes, bytearray)):
        raise IngestionValidationError("PDF payload must be bytes")
    if len(header_bytes) == 0:
        raise EmptyPdfError("PDF file is empty (0 bytes).")
    if not has_pdf_magic_bytes(header_bytes):
        raise CorruptPdfError(
            "Invalid PDF header: missing '%PDF-' signature in first 1024 bytes."
        )


def clean_extracted_page_text(text: str) -> str:#leans extracted text without removing important numbers, currencies, or units.
    """Clean extracted PDF text while preserving currency, units, and numeric symbols."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _CID_BULLET_PATTERN.sub("-", cleaned)
    cleaned = "".join(
        ch for ch in cleaned if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127)
    )
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_PATTERN.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_table_cell_text(value: Optional[str]) -> Optional[str]:
    """Clean one PDF table cell while keeping None distinct for span propagation."""
    if value is None:
        return None
    cleaned = clean_extracted_page_text(value)
    cleaned = cleaned.replace("\n", " ").replace("\t", " ")
    cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def _make_outside_bbox_predicate(
    bboxes: Sequence[Tuple[float, float, float, float]],
    *,
    tolerance: float = 1.0,
) -> Callable[[Dict[str, Any]], bool]:
    """Filter pdfplumber page objects strictly outside excluded table bboxes."""
    if not bboxes:
        return lambda _obj: True

    def _outside(obj: Dict[str, Any]) -> bool:
        ox0 = float(obj.get("x0", 0.0))
        otop = float(obj.get("top", 0.0))
        ox1 = float(obj.get("x1", ox0))
        obottom = float(obj.get("bottom", otop))
        for bx0, btop, bx1, bbottom in bboxes:
            if (
                ox1 > bx0 - tolerance
                and ox0 < bx1 + tolerance
                and obottom > btop - tolerance
                and otop < bbottom + tolerance
            ):
                return False
        return True

    return _outside


def _group_words_into_lines(
    words: Sequence[Dict[str, Any]],
    *,
    y_tolerance: float = 3.0,
) -> List[Dict[str, Any]]:
    """Group pdfplumber words with font attrs into ordered visual lines."""
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    lines: List[List[Dict[str, Any]]] = []
    current_line: List[Dict[str, Any]] = [sorted_words[0]]
    current_top = float(sorted_words[0]["top"])

    for word in sorted_words[1:]:
        wtop = float(word["top"])
        if abs(wtop - current_top) <= y_tolerance:
            current_line.append(word)
        else:
            lines.append(sorted(current_line, key=lambda w: float(w["x0"])))
            current_line = [word]
            current_top = wtop
    lines.append(sorted(current_line, key=lambda w: float(w["x0"])))

    visual_lines: List[Dict[str, Any]] = []
    for line_words in lines:
        raw_text = " ".join(str(w["text"]) for w in line_words)
        text = clean_extracted_page_text(raw_text)
        if not text:
            continue
        sizes = [float(w["size"]) for w in line_words if "size" in w and w["size"]]
        fontnames = [str(w.get("fontname", "")) for w in line_words]
        alpha_words = [
            (w, str(w.get("fontname", "")))
            for w in line_words
            if any(ch.isalpha() for ch in str(w["text"]))
        ]
        all_bold = bool(alpha_words) and all("bold" in fn.lower() for _, fn in alpha_words)
        visual_lines.append(
            {
                "y_top": min(float(w["top"]) for w in line_words),
                "y_bottom": max(float(w["bottom"]) for w in line_words),
                "x_left": min(float(w["x0"]) for w in line_words),
                "x_right": max(float(w["x1"]) for w in line_words),
                "text": text,
                "median_size": statistics.median(sizes) if sizes else 0.0,
                "all_bold": all_bold,
                "any_font": fontnames[0] if fontnames else "",
            }
        )
    return visual_lines


def _is_running_margin_line(
    line: Dict[str, Any],
    *,
    page_height: float,
    page_median_size: float,
) -> bool:
    """Identify short running headers/footers in top/bottom 8% page margins."""
    if page_height <= 0:
        return False
    in_margin = (
        line["y_top"] <= 0.08 * page_height
        or line["y_bottom"] >= 0.92 * page_height
    )
    if not in_margin:
        return False
    text = line["text"]
    if len(text) > 85:
        return False
    if _RUNNING_PAGE_CUE_PATTERN.search(text) or text.isdigit():
        return True
    if page_median_size > 0 and line["median_size"] <= 0.85 * page_median_size:
        return True
    return False


def _is_section_heading(
    line: Dict[str, Any],
    *,
    page_median_size: float,
    has_vertical_gap_above: bool,
) -> bool:
    """Deterministic visual section heading cue from font size/boldness."""
    text = line["text"]
    if len(text) > 120 or len(text) < 2:
        return False
    if _EXPLICIT_TABLE_CAPTION_PATTERN.match(text):
        return False
    if text.endswith(".") and not _NUMBERED_HEADING_PATTERN.match(text):
        return False
    if page_median_size > 0 and line["median_size"] >= 1.15 * page_median_size:
        return True
    if line["all_bold"] and has_vertical_gap_above:
        return True
    return False


def _detect_header_row_count(cleaned_rows: Sequence[Sequence[Optional[str]]]) -> int:
    """Detect whether a table uses a 1-row or 2-row stacked multi-level header."""
    if len(cleaned_rows) >= 3:
        row0 = cleaned_rows[0]
        row1 = cleaned_rows[1]
        row2 = cleaned_rows[2]
        row0_has_span = any(c is None for c in row0)
        row1_non_empty = [c for c in row1 if c]
        row1_has_nums = any(_NUMERIC_TOKEN_PATTERN.search(c) for c in row1_non_empty)
        row2_non_empty = [c for c in row2 if c]
        row2_has_nums = any(_NUMERIC_TOKEN_PATTERN.search(c) for c in row2_non_empty)
        if row0_has_span and row1_non_empty and not row1_has_nums:
            return 2
        # Also detect unmerged non-numeric subheader row above numeric body rows
        if (
            all(bool(c) for c in row0)
            and row1_non_empty
            and not row1_has_nums
            and row2_has_nums
            and len(set(c for c in row0 if c)) <= len(row0) // 2 + 1
            and any(row0[i] == row0[i - 1] for i in range(1, len(row0)))
        ):
            return 2
    return 1


def _is_valid_borderless_table(#checks whether a table without visible borders is genuinely a table, rather than normal prose.
    table_obj: Any,
    raw_rows: Sequence[Sequence[Optional[str]]],
    page_words: Sequence[Dict[str, Any]],
) -> bool:
    """Apply locked SPEC-09 §7.1 precision rules to reject borderless prose artifacts."""
    if not raw_rows or len(raw_rows) < 2:
        return False
    col_count = len(raw_rows[0])
    if col_count < 2:
        return False
    if any(len(row) != col_count for row in raw_rows):
        return False

    cleaned_grid: List[List[str]] = []
    non_empty_lengths: List[int] = []
    total_cells = 0
    for row in raw_rows:
        cleaned_row: List[str] = []
        for cell in row:
            total_cells += 1
            text = clean_table_cell_text(cell) or ""
            cleaned_row.append(text)
            if text:
                non_empty_lengths.append(len(text))
        cleaned_grid.append(cleaned_row)

    non_empty_row_indices = [
        idx for idx, row in enumerate(cleaned_grid) if any(cell for cell in row)
    ]
    if len(non_empty_row_indices) < 2:
        return False

    non_empty_lengths = [
        len(cleaned_grid[idx][c])
        for idx in non_empty_row_indices
        for c in range(col_count)
        if cleaned_grid[idx][c]
    ]
    total_cells = len(non_empty_row_indices) * col_count
    if total_cells == 0 or not non_empty_lengths:
        return False
    non_empty_ratio = len(non_empty_lengths) / total_cells
    if non_empty_ratio < 0.40:
        return False

    if statistics.median(non_empty_lengths) > 100 or max(non_empty_lengths) > 250:
        return False

    bx0, btop, bx1, bbottom = table_obj.bbox
    table_words = [
        w
        for w in page_words
        if float(w["x1"]) > bx0 - 1.0
        and float(w["x0"]) < bx1 + 1.0
        and float(w["bottom"]) > btop - 1.0
        and float(w["top"]) < bbottom + 1.0
    ]
    if not table_words:
        return False

    # Check vertical column dividers do not bisect words mid-word (prose-shredding guard)
    if hasattr(table_obj, "columns") and table_obj.columns:
        dividers = sorted(
            {
                round(float(col.bbox[0]), 2)
                for col in table_obj.columns[1:]
                if col.bbox[0] > bx0 + 1.0
            }
        )
        for div_x in dividers:
            for w in table_words:
                if float(w["x0"]) < div_x - 1.5 and float(w["x1"]) > div_x + 1.5:
                    return False

    # Verify adjacent non-empty cells in the same row have tabular gutters (>= 8.0 pt)
    if hasattr(table_obj, "rows") and table_obj.rows:
        gutter_gaps: List[float] = []
        col_x0s: List[List[float]] = [[] for _ in range(col_count)]
        col_x1s: List[List[float]] = [[] for _ in range(col_count)]

        for r_idx, t_row in enumerate(table_obj.rows):
            row_word_spans: List[Optional[Tuple[float, float]]] = []
            for c_idx, cell_bbox in enumerate(t_row.cells[:col_count]):
                if cell_bbox is None or not cleaned_grid[r_idx][c_idx]:
                    row_word_spans.append(None)
                    continue
                cx0, ctop, cx1, cbottom = cell_bbox
                c_words = [
                    w
                    for w in table_words
                    if cx0 <= ((float(w["x0"]) + float(w["x1"])) / 2.0) <= cx1
                    and ctop <= ((float(w["top"]) + float(w["bottom"])) / 2.0) <= cbottom
                ]
                if c_words:
                    wx0 = min(float(w["x0"]) for w in c_words)
                    wx1 = max(float(w["x1"]) for w in c_words)
                    col_x0s[c_idx].append(wx0)
                    col_x1s[c_idx].append(wx1)
                    row_word_spans.append((wx0, wx1))
                else:
                    row_word_spans.append(None)

            for c_idx in range(len(row_word_spans) - 1):
                left_span = row_word_spans[c_idx]
                right_span = row_word_spans[c_idx + 1]
                if left_span is not None and right_span is not None:
                    gutter_gaps.append(right_span[0] - left_span[1])

        if gutter_gaps and statistics.median(gutter_gaps) < 8.0:
            return False

        # Rule 5: >= 2 columns aligned within 15.0 pt across >= 50% of non-empty rows
        min_aligned_rows = math.ceil(0.50 * len(non_empty_row_indices))
        aligned_cols = 0
        for c_idx in range(col_count):
            x0s = col_x0s[c_idx]
            x1s = col_x1s[c_idx]
            if len(x0s) < min_aligned_rows:
                continue
            med_x0 = statistics.median(x0s)
            med_x1 = statistics.median(x1s)
            left_ok = sum(1 for x in x0s if abs(x - med_x0) <= 15.0) >= min_aligned_rows
            right_ok = sum(1 for x in x1s if abs(x - med_x1) <= 15.0) >= min_aligned_rows
            if left_ok or right_ok:
                aligned_cols += 1
        if aligned_cols < 2:
            return False

    # Rule 6: 2-column narrative prose rejection guard
    if col_count == 2:
        non_empty_rows = [r for r in cleaned_grid if r[0] or r[1]]
        long_both = sum(
            1
            for r in non_empty_rows
            if len(r[0]) >= 30
            and len(r[0].split()) >= 5
            and len(r[1]) >= 30
            and len(r[1].split()) >= 5
        )
        col_has_structured_cues = False
        for c_idx in range(2):
            vals = [r[c_idx] for r in non_empty_rows if r[c_idx]]
            if not vals:
                continue
            if any(_NUMERIC_TOKEN_PATTERN.search(v) for v in vals):
                col_has_structured_cues = True
                break
            if statistics.median(len(v.split()) for v in vals) <= 3:
                col_has_structured_cues = True
                break
        if (
            non_empty_rows
            and (long_both / len(non_empty_rows)) >= 0.75
            and not col_has_structured_cues
        ):
            return False

    return True


def _extract_table_caption(
    table_y_top: float,
    candidate_lines: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], bool]:
    """Find caption/title line within 40 pt above table_y_top."""
    above = [
        line
        for line in candidate_lines
        if 0.0 <= (table_y_top - line["y_bottom"]) <= 40.0
    ]
    if not above:
        return None, False
    nearest = max(above, key=lambda l: l["y_bottom"])
    text = nearest["text"].strip()
    if len(text) > 120:
        return None, False
    if _EXPLICIT_TABLE_CAPTION_PATTERN.match(text):
        return text, True
    if nearest["all_bold"] or _NUMBERED_HEADING_PATTERN.match(text):
        return text, True
    if not text.endswith(".") and len(text.split()) <= 12:
        return text, False
    return None, False


class BasePdfExtractor(ABC):
    """Protocol-agnostic PDF extractor allowing future OCR fallback substitution."""

    @abstractmethod
    def extract(self, source: Union[str, Path, bytes]) -> ExtractedPdfDocument:
        """Extract ordered spatial prose blocks and structured tables from a PDF."""

"""
PdfPlumberExtractor:
1. Validate the PDF and check page count.
2. Extract text and detect tables.
3. Exclude table content from prose extraction.
4. Identify headings and paragraphs.
5. Preserve reading order of text and tables.
6. Enforce extraction limits and return results.
"""
class PdfPlumberExtractor(BasePdfExtractor):
    """Deterministic non-OCR PDF extractor built on pypdf preflight + pdfplumber."""

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()

    def extract(self, source: Union[str, Path, bytes]) -> ExtractedPdfDocument:
        if isinstance(source, (str, Path)):
            path = Path(source)
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                raise CorruptPdfError(f"Unable to read staged PDF: {exc}") from exc
        elif isinstance(source, (bytes, bytearray)):
            raw_bytes = bytes(source)
        else:
            raise IngestionValidationError(
                f"PDF source must be path or bytes, got {type(source).__name__}"
            )

        validate_pdf_magic_bytes(raw_bytes)

        # Preflight via pypdf: encryption, zero pages, page cap, structural syntax
        try:
            reader = pypdf.PdfReader(BytesIO(raw_bytes))
            if reader.is_encrypted:
                raise EncryptedPdfError("Password-protected PDFs are not supported.")
            page_count = len(reader.pages)
        except (EncryptedPdfError, PdfLimitError, EmptyPdfError):
            raise
        except FileNotDecryptedError as exc:
            raise EncryptedPdfError("Password-protected PDFs are not supported.") from exc
        except EmptyFileError as exc:
            raise EmptyPdfError("PDF file is empty (0 bytes).") from exc
        except (
            PdfReadError,
            PdfStreamError,
            EOFError,
            ValueError,
            OSError,
            struct.error,
        ) as exc:
            raise CorruptPdfError(f"Malformed or corrupt PDF file: {exc}") from exc

        if page_count == 0:
            raise EmptyPdfError("PDF contains zero pages.")
        if page_count > self.config.max_pdf_pages:
            raise PdfLimitError(
                f"PDF has {page_count} pages, exceeding limit of {self.config.max_pdf_pages}.",
                error_code="PAGE_LIMIT_EXCEEDED",
            )

        extracted_pages: List[ExtractedPdfPage] = []
        total_chars = 0
        total_non_ws_chars = 0
        total_tables = 0
        any_images = False
        block_seq = 0
        active_heading = "Page 1"

        try:
            with pdfplumber.open(BytesIO(raw_bytes)) as pdf:
                for page_idx, page in enumerate(pdf.pages, start=1):
                    if active_heading.startswith("Page ") and len(extracted_pages) < page_idx:
                        active_heading = f"Page {page_idx}"

                    width = float(page.width)
                    height = float(page.height)
                    has_images = bool(page.images)
                    any_images = any_images or has_images

                    page_words = page.extract_words(extra_attrs=["fontname", "size"])
                    page_sizes = [
                        float(w["size"])
                        for w in page_words
                        if "size" in w and w["size"]
                    ]
                    page_median_size = (
                        statistics.median(page_sizes) if page_sizes else 11.0
                    )

                    # Pass 1: Bordered tables
                    accepted_table_items: List[Tuple[Any, List[List[Optional[str]]], str]] = []
                    raw_bordered = page.find_tables(table_settings=_BORDERED_TABLE_SETTINGS)
                    for tbl in raw_bordered:
                        rows = tbl.extract()
                        if rows and len(rows) >= 1 and len(rows[0]) >= 2:
                            cleaned_rows = [
                                [clean_table_cell_text(cell) for cell in row]
                                for row in rows
                            ]
                            if any(any(bool(c) for c in r) for r in cleaned_rows):
                                accepted_table_items.append((tbl, cleaned_rows, "lines"))

                    bordered_bboxes = [t[0].bbox for t in accepted_table_items]

                    # Pass 2: Borderless tables on regions outside bordered tables
                    filtered_for_borderless = page.filter(
                        _make_outside_bbox_predicate(bordered_bboxes, tolerance=1.0)
                    )
                    raw_borderless = filtered_for_borderless.find_tables(
                        table_settings=_BORDERLESS_TABLE_SETTINGS
                    )
                    for tbl in raw_borderless:
                        rows = tbl.extract()
                        if _is_valid_borderless_table(tbl, rows, page_words):
                            cleaned_rows = [
                                [clean_table_cell_text(cell) for cell in row]
                                for row in rows
                            ]
                            cleaned_rows = [
                                r for r in cleaned_rows if any(bool(c) for c in r)
                            ]
                            if len(cleaned_rows) >= 2:
                                accepted_table_items.append((tbl, cleaned_rows, "text"))

                    total_tables += len(accepted_table_items)
                    if total_tables > self.config.max_tables_per_doc:
                        raise PdfLimitError(
                            f"PDF exceeds maximum allowed tables ({self.config.max_tables_per_doc}).",
                            error_code="TABLE_LIMIT_EXCEEDED",
                        )

                    all_table_bboxes = [t[0].bbox for t in accepted_table_items]
                    outside_tables = _make_outside_bbox_predicate(
                        all_table_bboxes, tolerance=1.0
                    )
                    non_table_words = [w for w in page_words if outside_tables(w)]
                    visual_lines = _group_words_into_lines(non_table_words)

                    # Remove running header/footer lines in top/bottom 8% margins
                    body_lines = [
                        line
                        for line in visual_lines
                        if not _is_running_margin_line(
                            line,
                            page_height=height,
                            page_median_size=page_median_size,
                        )
                    ]

                    # Walk tables and non-table visual lines together in reading order
                    accepted_table_items.sort(
                        key=lambda item: (round(float(item[0].bbox[1]), 1), round(float(item[0].bbox[0]), 1))
                    )
                    line_idx = 0
                    tbl_idx = 0
                    page_prose_blocks: List[ExtractedProseBlock] = []
                    page_tables: List[ExtractedTable] = []

                    prev_line_bottom: Optional[float] = None
                    line_heights = [
                        max(6.0, l["y_bottom"] - l["y_top"]) for l in body_lines
                    ]
                    median_lh = statistics.median(line_heights) if line_heights else 12.0

                    pending_para_lines: List[Dict[str, Any]] = []
                    pending_heading = active_heading

                    def _flush_prose() -> None:
                        nonlocal block_seq, total_chars, total_non_ws_chars
                        if not pending_para_lines:
                            return
                        joined = clean_extracted_page_text(
                            "\n".join(l["text"] for l in pending_para_lines)
                        )
                        if joined:
                            total_chars += len(joined)
                            total_non_ws_chars += sum(1 for ch in joined if not ch.isspace())
                            if total_chars > self.config.max_extracted_chars:
                                raise PdfLimitError(
                                    f"Extracted text exceeds limit of {self.config.max_extracted_chars} chars.",
                                    error_code="EXTRACTED_TEXT_LIMIT_EXCEEDED",
                                )
                            page_prose_blocks.append(
                                ExtractedProseBlock(
                                    page_number=page_idx,
                                    y_top=pending_para_lines[0]["y_top"],
                                    x_left=min(l["x_left"] for l in pending_para_lines),
                                    block_seq=block_seq,
                                    section_heading=pending_heading,
                                    text=joined,
                                )
                            )
                            block_seq += 1
                        pending_para_lines.clear()

                    while line_idx < len(body_lines) or tbl_idx < len(accepted_table_items):
                        next_line_y = (
                            body_lines[line_idx]["y_top"]
                            if line_idx < len(body_lines)
                            else float("inf")
                        )
                        next_tbl_y = (
                            float(accepted_table_items[tbl_idx][0].bbox[1])
                            if tbl_idx < len(accepted_table_items)
                            else float("inf")
                        )

                        if next_line_y <= next_tbl_y:
                            line = body_lines[line_idx]
                            line_idx += 1
                            gap_above = (
                                (line["y_top"] - prev_line_bottom)
                                if prev_line_bottom is not None
                                else median_lh * 2.0
                            )
                            is_heading = _is_section_heading(#identifies headings using font size and bold formatting.
                                line,
                                page_median_size=page_median_size,
                                has_vertical_gap_above=(gap_above > 0.6 * median_lh),
                            )
                            if is_heading:
                                _flush_prose()
                                active_heading = line["text"]
                                pending_heading = active_heading
                                pending_para_lines.append(line)
                            elif gap_above > 1.5 * median_lh and pending_para_lines:
                                _flush_prose()
                                pending_heading = active_heading
                                pending_para_lines.append(line)
                            else:
                                if not pending_para_lines:
                                    pending_heading = active_heading
                                pending_para_lines.append(line)
                            prev_line_bottom = line["y_bottom"]
                        else:
                            # Table arrives: flush prose strictly BEFORE table to prevent merging across gap
                            _flush_prose()
                            tbl_obj, cleaned_rows, strategy = accepted_table_items[tbl_idx]
                            tbl_idx += 1
                            bx0, btop, _bx1, bbottom = tbl_obj.bbox
                            table_title, has_caption = _extract_table_caption(
                                float(btop), body_lines
                            )
                            h_count = _detect_header_row_count(cleaned_rows)
                            raw_tuple = tuple(tuple(r) for r in cleaned_rows)

                            for r in raw_tuple:
                                for c in r:
                                    if c:
                                        total_chars += len(c)
                                        total_non_ws_chars += sum(
                                            1 for ch in c if not ch.isspace()
                                        )
                            if total_chars > self.config.max_extracted_chars:
                                raise PdfLimitError(
                                    f"Extracted text exceeds limit of {self.config.max_extracted_chars} chars.",
                                    error_code="EXTRACTED_TEXT_LIMIT_EXCEEDED",
                                )

                            page_tables.append(
                                ExtractedTable(
                                    page_number=page_idx,
                                    y_top=float(btop),
                                    y_bottom=float(bbottom),
                                    x_left=float(bx0),
                                    block_seq=block_seq,
                                    section_heading=active_heading,
                                    table_title=table_title,
                                    has_explicit_caption=has_caption,
                                    raw_rows=raw_tuple,
                                    header_row_count=h_count,
                                    detection_strategy=strategy,
                                )
                            )
                            block_seq += 1
                            prev_line_bottom = float(bbottom)

                    _flush_prose()
                    extracted_pages.append(
                        ExtractedPdfPage(
                            page_number=page_idx,
                            width=width,
                            height=height,
                            prose_blocks=tuple(page_prose_blocks),
                            tables=tuple(page_tables),
                            has_images=has_images,
                        )
                    )
        except (
            EncryptedPdfError,
            EmptyPdfError,
            PdfLimitError,
            CorruptPdfError,
            ScannedPdfError,
        ):
            raise
        except PDFEncryptionError as exc:
            raise EncryptedPdfError("Password-protected PDFs are not supported.") from exc
        except (
            PDFSyntaxError,
            PDFException,
            EOFError,
            ValueError,
            OSError,
            struct.error,
        ) as exc:
            raise CorruptPdfError(f"Failed to parse PDF document: {exc}") from exc

        if total_non_ws_chars < self.config.min_text_chars:
            if any_images or page_count > 0:
                raise ScannedPdfError(
                    "Scanned or image-only PDFs require OCR, which is not enabled."
                )
            raise EmptyPdfError("PDF contains insufficient usable text.")

        return ExtractedPdfDocument(
            page_count=page_count,
            pages=tuple(extracted_pages),
            extracted_char_count=total_chars,
        )
