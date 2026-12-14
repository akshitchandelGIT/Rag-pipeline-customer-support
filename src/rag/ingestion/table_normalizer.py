"""Structured PDF table normalization, stitching, and table-aware WordPiece chunking.

Stage 2 & Stage 3 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§6A.1–§6A.4)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-07..FR-10, §7.2, §8.2)
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.rag.chunking.engine import split_sentences_preserving_whitespace
from src.rag.chunking.models import (
    DEFAULT_CHUNKING_VERSION,
    DocumentChunk,
    compute_content_hash,
    estimate_tokens,
    generate_chunk_id,
)
from src.rag.ingestion.exceptions import IngestionValidationError
from src.rag.ingestion.models import (
    DEFAULT_EMBED_MAX_TOKENS,
    ExtractedPdfDocument,
    ExtractedPdfPage,
    ExtractedTable,
    NormalizedTable,
)
from src.rag.ingestion.pdf_extractor import clean_table_cell_text


def flatten_table_headers(#It prepares the column names. For example, if a table has multiple header levels, it combines them into one header:
    header_rows: Sequence[Sequence[Optional[str]]],
) -> Tuple[str, ...]:
    """Propagate merged header colspans and join multi-level headers with ' > '."""
    if not header_rows:
        return ()
    col_count = len(header_rows[0])
    if col_count == 0:
        return ()

    propagated: List[List[str]] = []
    for row in header_rows:
        row_vals: List[str] = []
        last_label = ""
        for idx in range(col_count):
            raw = row[idx] if idx < len(row) else None
            cleaned = clean_table_cell_text(raw)
            if cleaned is None:
                # None indicates merged colspan/rowspan slot: inherit left label
                row_vals.append(last_label)
            elif cleaned == "":
                last_label = ""
                row_vals.append("")
            else:
                last_label = cleaned
                row_vals.append(cleaned)
        propagated.append(row_vals)

    headers: List[str] = []
    for c_idx in range(col_count):
        parts: List[str] = []
        for level_row in propagated:
            val = level_row[c_idx]
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        headers.append(" > ".join(parts) if parts else f"Column {c_idx + 1}")

    return tuple(headers)


def _normalize_body_rows(#It cleans the table cells and associates each value with its column name.
    headers: Tuple[str, ...],
    body_rows: Sequence[Sequence[Optional[str]]],
    *,
    initial_col0_label: str = "",
) -> Tuple[Tuple[Tuple[Tuple[str, str], ...], ...], str]:
    """Clean body cells and propagate vertical rowspan None slots in col 0."""
    col_count = len(headers)
    last_col0 = initial_col0_label
    normalized: List[Tuple[Tuple[str, str], ...]] = []

    for row in body_rows:
        row_vals: List[str] = []
        for c_idx in range(col_count):
            raw = row[c_idx] if c_idx < len(row) else ""
            if raw is None:
                if c_idx == 0 and last_col0:
                    row_vals.append(last_col0)
                else:
                    row_vals.append("")
            else:
                cleaned = clean_table_cell_text(raw) or ""
                if c_idx == 0:
                    last_col0 = cleaned
                row_vals.append(cleaned)
        if any(row_vals):
            normalized.append(
                tuple((headers[i], row_vals[i]) for i in range(col_count))
            )

    return tuple(normalized), last_col0


def normalize_table(#It combines the headers, body rows, and document metadata into a NormalizedTable.
    extracted: ExtractedTable,
    *,
    table_index: int,
    document_id: str,
    org_id: str,
    access_level: str,
    title: str,
) -> NormalizedTable:
    """Normalize one ExtractedTable into an immutable NormalizedTable."""
    h_count = min(extracted.header_row_count, len(extracted.raw_rows))
    headers = flatten_table_headers(extracted.raw_rows[:h_count])
    body_rows, _ = _normalize_body_rows(headers, extracted.raw_rows[h_count:])
    table_title = (
        extracted.table_title
        or f"Table {table_index + 1} (Page {extracted.page_number})"
    )

    return NormalizedTable(
        table_id=f"tbl-{table_index + 1:03d}",
        table_index=table_index,
        table_title=table_title,
        section_heading=extracted.section_heading,
        page_start=extracted.page_number,
        page_end=extracted.page_number,
        last_y_bottom=extracted.y_bottom,
        y_top=extracted.y_top,
        x_left=extracted.x_left,
        block_seq=extracted.block_seq,
        headers=headers,
        header_row_count=h_count,
        rows=body_rows,
        document_id=document_id,
        org_id=org_id,
        access_level=access_level,
        title=title,
    )


@dataclass
class _TableBuildState:
    extracted: ExtractedTable
    headers: Tuple[str, ...]
    header_row_count: int
    rows: List[Tuple[Tuple[str, str], ...]]
    last_col0: str
    page_start: int
    page_end: int
    last_y_bottom: float
    table_title: Optional[str]


def _can_stitch_continuation(#checks whether two tables from consecutive pages are likely parts of the same table.
    prev_state: _TableBuildState,
    prev_page_height: float,
    next_tbl: ExtractedTable,
    next_page_height: float,
    *,
    intervening_prose: bool,
) -> bool:
    if intervening_prose:
        return False
    if next_tbl.page_number != prev_state.page_end + 1:
        return False
    if prev_state.last_y_bottom < 0.75 * prev_page_height:
        return False
    if next_tbl.y_top > 0.25 * next_page_height:
        return False
    if next_tbl.has_explicit_caption:
        return False
    if not next_tbl.raw_rows or len(next_tbl.raw_rows[0]) != len(prev_state.headers):
        return False
    return True


def stitch_multipage_tables(#goes through all extracted tables, applies that check, and joins their rows when the conditions match.
    extracted_doc: ExtractedPdfDocument,
    *,
    document_id: str,
    org_id: str,
    access_level: str,
    title: str,
) -> Tuple[NormalizedTable, ...]:
    """Normalize all extracted tables and stitch split multi-page continuations."""
    page_heights: Dict[int, float] = {
        p.page_number: p.height for p in extracted_doc.pages
    }

    # Combine prose and tables in strict extraction sequence so intervening prose blocks stitching
    events: List[Tuple[int, int, str, object]] = []
    for page in extracted_doc.pages:
        for prose in page.prose_blocks:
            events.append((page.page_number, prose.block_seq, "prose", prose))
        for tbl in page.tables:
            events.append((page.page_number, tbl.block_seq, "table", tbl))
    events.sort(key=lambda e: (e[0], e[1]))

    completed: List[_TableBuildState] = []
    active: Optional[_TableBuildState] = None
    intervening_prose = False

    for page_num, _seq, kind, payload in events:
        if kind == "prose":
            intervening_prose = True
            continue

        tbl = payload
        assert isinstance(tbl, ExtractedTable)
        if active is not None and _can_stitch_continuation(
            active,
            page_heights[active.page_end],
            tbl,
            page_heights[page_num],
            intervening_prose=intervening_prose,
        ):
            h_count = active.header_row_count
            if (
                len(tbl.raw_rows) >= h_count
                and flatten_table_headers(tbl.raw_rows[:h_count]) == active.headers
            ):
                body_slice = tbl.raw_rows[h_count:]
            else:
                body_slice = tbl.raw_rows

            more_rows, next_col0 = _normalize_body_rows(
                active.headers,
                body_slice,
                initial_col0_label=active.last_col0,
            )
            active.rows.extend(more_rows)
            active.last_col0 = next_col0
            active.page_end = tbl.page_number
            active.last_y_bottom = tbl.y_bottom
            intervening_prose = False
            continue

        if active is not None:
            completed.append(active)

        h_count = min(tbl.header_row_count, len(tbl.raw_rows))
        headers = flatten_table_headers(tbl.raw_rows[:h_count])
        rows, last_col0 = _normalize_body_rows(headers, tbl.raw_rows[h_count:])
        active = _TableBuildState(
            extracted=tbl,
            headers=headers,
            header_row_count=h_count,
            rows=list(rows),
            last_col0=last_col0,
            page_start=tbl.page_number,
            page_end=tbl.page_number,
            last_y_bottom=tbl.y_bottom,
            table_title=tbl.table_title,
        )
        intervening_prose = False

    if active is not None:
        completed.append(active)

    results: List[NormalizedTable] = []
    for idx, state in enumerate(completed):
        resolved_title = (
            state.table_title
            or f"Table {idx + 1} (Page {state.page_start})"
        )
        results.append(
            NormalizedTable(
                table_id=f"tbl-{idx + 1:03d}",
                table_index=idx,
                table_title=resolved_title,
                section_heading=state.extracted.section_heading,
                page_start=state.page_start,
                page_end=state.page_end,
                last_y_bottom=state.last_y_bottom,
                y_top=state.extracted.y_top,
                x_left=state.extracted.x_left,
                block_seq=state.extracted.block_seq,
                headers=state.headers,
                header_row_count=state.header_row_count,
                rows=tuple(state.rows),
                document_id=document_id,
                org_id=org_id,
                access_level=access_level,
                title=title,
            )
        )

    return tuple(results)


# =============================================================================
# Stage 3: WordPiece-Bounded Text Splitting & Table-Aware Chunking (SPEC-09 §8.2)
# =============================================================================

_WORD_SPACE_PATTERN = re.compile(r"\S+\s*")
_LIST_ITEM_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def _collect_unit_breakpoints(text: str) -> List[int]:
    """Collect ordered end offsets preserving paragraphs, list items, and sentences."""
    raw_lines = text.splitlines(keepends=True)
    spans: List[Tuple[int, int, str, bool]] = []
    pos = 0
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx]
        if _LIST_ITEM_LINE_RE.match(line):
            item_start = pos
            pos += len(line)
            idx += 1
            while idx < len(raw_lines):
                nxt = raw_lines[idx]
                if not nxt.strip() or _LIST_ITEM_LINE_RE.match(nxt):
                    break
                pos += len(nxt)
                idx += 1
            spans.append((item_start, pos, text[item_start:pos], True))
            continue
        line_start = pos
        pos += len(line)
        spans.append((line_start, pos, line, False))
        idx += 1

    breakpoints: List[int] = []
    # Merge consecutive plain prose lines cleanly so wrapped PDF lines break on sentences
    i = 0
    while i < len(spans):
        s_start, s_end, _, is_list = spans[i]
        if is_list:
            breakpoints.append(s_end)
            i += 1
            continue
        prose_end = s_end
        j = i + 1
        while j < len(spans) and not spans[j][3]:
            prose_end = spans[j][1]
            j += 1
        sub_pos = s_start
        for sent in split_sentences_preserving_whitespace(text[s_start:prose_end]):
            sub_pos += len(sent)
            breakpoints.append(sub_pos)
        i = j

    if not breakpoints or breakpoints[-1] != len(text):
        breakpoints.append(len(text))
    return sorted(set(breakpoints))


def _binary_fit_prefix(
    text: str,
    render_candidate: Callable[[str], str],
    token_counter: Callable[[str], int],
    max_tokens: int,
) -> int:
    """Find longest non-empty prefix text[:end] fitting within max_tokens."""
    if not text:
        return 0
    if token_counter(render_candidate(text[:1])) > max_tokens:
        raise IngestionValidationError(
            "Chunk header metadata leaves zero WordPiece budget for content."
        )
    lo = 1
    hi = len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if token_counter(render_candidate(text[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return lo


def split_text_to_fit_budget(
    text: str,
    render_candidate: Callable[[str], str],
    token_counter: Callable[[str], int],
    max_tokens: int,
    *,
    overlap_tokens: int = 0,
) -> List[str]:
    """Deterministically split text along sentence/list -> word -> char boundaries with optional WordPiece overlap."""
    if isinstance(overlap_tokens, bool) or overlap_tokens < 0:
        raise IngestionValidationError("overlap_tokens must be a non-negative integer")

    cleaned = text.strip()
    if not cleaned:
        return []
    if token_counter(render_candidate(cleaned)) <= max_tokens:
        return [cleaned]

    # Sliding-window WordPiece splitter within one logical section (handles overlap >= 0)
    base_tok = token_counter("")
    unit_ends = _collect_unit_breakpoints(cleaned)
    word_matches = list(re.finditer(r"\S+", cleaned))
    word_starts = [m.start() for m in word_matches]
    word_ends = [m.end() for m in word_matches]

    def _fit_from(start: int, min_end: int) -> int:
        u_idx = bisect_right(unit_ends, min_end)
        if u_idx < len(unit_ends):
            cand_u = unit_ends[u_idx:]
            if token_counter(render_candidate(cleaned[start : cand_u[0]].strip())) <= max_tokens:
                lo, hi = 0, len(cand_u) - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if (
                        token_counter(
                            render_candidate(cleaned[start : cand_u[mid]].strip())
                        )
                        <= max_tokens
                    ):
                        lo = mid
                    else:
                        hi = mid - 1
                return cand_u[lo]

        w_idx = bisect_right(word_ends, min_end)
        if w_idx < len(word_ends):
            cand_w = word_ends[w_idx:]
            if token_counter(render_candidate(cleaned[start : cand_w[0]].strip())) <= max_tokens:
                lo, hi = 0, len(cand_w) - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if (
                        token_counter(
                            render_candidate(cleaned[start : cand_w[mid]].strip())
                        )
                        <= max_tokens
                    ):
                        lo = mid
                    else:
                        hi = mid - 1
                return cand_w[lo]

        cut = _binary_fit_prefix(
            cleaned[start:], render_candidate, token_counter, max_tokens
        )
        end_pos = start + cut
        if end_pos <= min_end:
            raise IngestionValidationError(
                "Overlap plus metadata leaves zero room for forward token progress."
            )
        return end_pos

    pieces: List[str] = []
    start = 0
    prev_end = 0
    n = len(cleaned)
    while start < n:
        while start < n and cleaned[start].isspace():
            start += 1
        if start >= n:
            break
        end = _fit_from(start, max(start, prev_end))
        piece = cleaned[start:end].strip()
        if not piece:
            break
        pieces.append(piece)
        if end >= n:
            break

        next_start = end
        if overlap_tokens > 0:
            lo_w = bisect_right(word_starts, start)
            hi_w = bisect_left(word_starts, end)
            ws_slice = word_starts[lo_w:hi_w]
            next_word_idx = bisect_right(word_ends, end)
            min_next_end = (
                word_ends[next_word_idx] if next_word_idx < len(word_ends) else n
            )
            if ws_slice:
                lo, hi = 0, len(ws_slice)
                while lo < hi:
                    mid = (lo + hi) // 2
                    pos = ws_slice[mid]
                    tail_wp = max(0, token_counter(cleaned[pos:end].strip()) - base_tok)
                    fits_next = (
                        token_counter(
                            render_candidate(cleaned[pos:min_next_end].strip())
                        )
                        <= max_tokens
                    )
                    if tail_wp <= overlap_tokens and fits_next:
                        hi = mid
                    else:
                        lo = mid + 1
                if lo < len(ws_slice):
                    next_start = ws_slice[lo]

        prev_end = end
        start = next_start

    return [p for p in pieces if p]


def _trim_label(text: str, target_len: int) -> str:
    if len(text) <= target_len:
        return text
    if target_len <= 3:
        return text[:target_len]
    return text[: target_len - 3].rstrip() + "..."


def _build_table_header_prefix(
    table: NormalizedTable,
    active_columns: Sequence[str],
    part_tag: str,
    token_counter: Callable[[str], int],
    max_tokens: int,
) -> str:
    """Build compact table header prefix bounded cleanly within WordPiece budget."""
    page_range = (
        str(table.page_start)
        if table.page_start == table.page_end
        else f"{table.page_start}-{table.page_end}"
    )
    max_header_tokens = min(128, max(32, max_tokens // 2))

    doc_t = table.title
    sec_t = table.section_heading
    tbl_t = table.table_title
    cols_list = list(active_columns)

    def _render() -> str:
        breadcrumb = (
            f"[Document: {doc_t} > {sec_t} > Page {page_range} "
            f"| Type: table | Table: {tbl_t} ({part_tag})]"
        )
        cols_line = f"TableID: {table.table_id} | Columns: {' | '.join(cols_list)}"
        return f"{breadcrumb}\n{cols_line}"

    prefix = _render()
    while token_counter(prefix) > max_header_tokens:
        lengths = [len(doc_t), len(sec_t), len(tbl_t)]
        if max(lengths) <= 16:
            break
        idx = lengths.index(max(lengths))
        if idx == 0:
            doc_t = _trim_label(doc_t, max(12, len(doc_t) * 3 // 4))
        elif idx == 1:
            sec_t = _trim_label(sec_t, max(12, len(sec_t) * 3 // 4))
        else:
            tbl_t = _trim_label(tbl_t, max(12, len(tbl_t) * 3 // 4))
        prefix = _render()

    # If narrow column-subset headers alone are long, shorten individual column names
    while token_counter(prefix) > max(max_header_tokens, max_tokens - 48):
        max_col_len = max((len(c) for c in cols_list), default=0)
        if max_col_len <= 16:
            break
        c_idx = max(range(len(cols_list)), key=lambda i: len(cols_list[i]))
        cols_list[c_idx] = _trim_label(
            cols_list[c_idx], max(12, len(cols_list[c_idx]) * 3 // 4)
        )
        prefix = _render()

    return prefix


def _format_table_row(#Convert table rows into text lines with column names and values, suitable for chunking.
    row_num: int,
    pairs: Sequence[Tuple[str, str]],
) -> str:
    body = " | ".join(f"{col} = {val}" for col, val in pairs)
    return f"Row {row_num}: {body}"


def chunk_normalized_table(#Break the table into chunks that fit within a specified token limit, while preserving table structure and context.
    table: NormalizedTable,
    *,
    token_counter: Callable[[str], int],
    max_tokens: int = DEFAULT_EMBED_MAX_TOKENS,
    source: Optional[str] = None,
    category: Optional[str] = None,
) -> List[DocumentChunk]:
    """Render a NormalizedTable into WordPiece-bounded header-paired DocumentChunks.

    Small tables stay atomic; large tables split cleanly along row boundaries (or
    active-column groups / single-cell sentence-word-char splits for wide/long rows),
    repeating document/section/table/column provenance in every chunk.
    """
    if max_tokens < 64:
        raise IngestionValidationError("max_tokens must be >= 64")

    planned_specs: List[Tuple[Tuple[str, ...], List[str], Optional[str]]] = []
    worst_part = "Part 999/999 (Cols 999-999 cont.)"

    if not table.rows:
        planned_specs.append((table.headers, [], None))
    else:
        placeholder_prefix = _build_table_header_prefix(
            table, table.headers, "Part 999/999", token_counter, max_tokens
        )
        active_row_lines: List[str] = []

        def _flush_active_rows() -> None:
            if active_row_lines:
                planned_specs.append((table.headers, list(active_row_lines), None))
                active_row_lines.clear()

        for r_idx, row_pairs in enumerate(table.rows, start=1):
            row_line = _format_table_row(r_idx, row_pairs)
            candidate_lines = active_row_lines + [row_line]
            candidate_text = f"{placeholder_prefix}\n" + "\n".join(candidate_lines)

            if token_counter(candidate_text) <= max_tokens:
                active_row_lines.append(row_line)
                continue

            _flush_active_rows()

            # Check whether this single row alone fits with all table headers
            single_text = f"{placeholder_prefix}\n{row_line}"
            if token_counter(single_text) <= max_tokens:
                active_row_lines.append(row_line)
                continue

            # Extra-wide or oversized single row fallback
            col0_name, col0_val = row_pairs[0]
            if len(row_pairs) == 1:
                col_groups: List[List[Tuple[int, str, str]]] = [[(1, col0_name, col0_val)]]
            else:
                col_groups = []
                cur_grp: List[Tuple[int, str, str]] = []
                for c_num in range(2, len(row_pairs) + 1):
                    c_name, c_val = row_pairs[c_num - 1]
                    test_grp = cur_grp + [(c_num, c_name, c_val)]
                    active_cols = (col0_name,) + tuple(item[1] for item in test_grp)
                    grp_prefix = _build_table_header_prefix(
                        table, active_cols, worst_part, token_counter, max_tokens
                    )
                    grp_line = _format_table_row(
                        r_idx,
                        [(col0_name, col0_val)]
                        + [(item[1], item[2]) for item in test_grp],
                    )
                    if cur_grp and token_counter(f"{grp_prefix}\n{grp_line}") > max_tokens:
                        col_groups.append(cur_grp)
                        cur_grp = [(c_num, c_name, c_val)]
                    else:
                        cur_grp = test_grp
                if cur_grp:
                    col_groups.append(cur_grp)

            for grp in col_groups:
                if len(row_pairs) == 1:
                    active_cols = (col0_name,)
                    grp_pairs: Sequence[Tuple[str, str]] = [(col0_name, col0_val)]
                    col_note = f"Cols 1-1"
                else:
                    active_cols = (col0_name,) + tuple(item[1] for item in grp)
                    grp_pairs = [(col0_name, col0_val)] + [
                        (item[1], item[2]) for item in grp
                    ]
                    col_note = f"Cols {grp[0][0]}-{grp[-1][0]}"

                grp_prefix = _build_table_header_prefix(
                    table, active_cols, worst_part, token_counter, max_tokens
                )
                grp_line = _format_table_row(r_idx, grp_pairs)
                if token_counter(f"{grp_prefix}\n{grp_line}") <= max_tokens:
                    planned_specs.append((active_cols, [grp_line], col_note))
                    continue

                # Oversized single cell fallback (zero characters dropped)
                # 1) Emit oversized col_0 separately if needed
                c0_prefix = _build_table_header_prefix(
                    table, (col0_name,), worst_part, token_counter, max_tokens
                )
                c0_line = _format_table_row(r_idx, [(col0_name, col0_val)])
                if token_counter(f"{c0_prefix}\n{c0_line}") > max_tokens:
                    c0_pieces = split_text_to_fit_budget(
                        col0_val,
                        lambda piece: f"{c0_prefix}\nRow {r_idx}: {col0_name} (cont.) = {piece}",
                        token_counter,
                        max_tokens,
                    )
                    for piece in c0_pieces:
                        planned_specs.append(
                            (
                                (col0_name,),
                                [f"Row {r_idx}: {col0_name} (cont.) = {piece}"],
                                "Cols 1-1 cont.",
                            )
                        )
                    col0_ref = _trim_label(col0_val, 32)
                else:
                    col0_ref = col0_val
                    if len(row_pairs) == 1:
                        planned_specs.append(((col0_name,), [c0_line], "Cols 1-1"))

                # 2) Split each oversized col_j cell in this group individually
                if len(row_pairs) > 1:
                    emitted_c0_full = token_counter(f"{c0_prefix}\n{c0_line}") > max_tokens
                    for c_num, c_name, c_val in grp:
                        pair_cols = (col0_name, c_name)
                        pair_prefix = _build_table_header_prefix(
                            table, pair_cols, worst_part, token_counter, max_tokens
                        )
                        active_ref = col0_ref
                        # Ensure at least ~32 tokens of room remain for cell splitting
                        probe = (
                            f"{pair_prefix}\nRow {r_idx}: {col0_name} = {active_ref} "
                            f"| {c_name} (cont.) = X"
                        )
                        if token_counter(probe) > max_tokens - 32:
                            if not emitted_c0_full:
                                planned_specs.append(((col0_name,), [c0_line], "Cols 1-1"))
                                emitted_c0_full = True
                            active_ref = _trim_label(col0_val, 24)
                            probe_trimmed = (
                                f"{pair_prefix}\nRow {r_idx}: {col0_name} = {active_ref} "
                                f"| {c_name} (cont.) = X"
                            )
                            if token_counter(probe_trimmed) > max_tokens - 32:
                                active_ref = ""

                        pair_line = _format_table_row(
                            r_idx,
                            (
                                [(col0_name, active_ref), (c_name, c_val)]
                                if active_ref
                                else [(c_name, c_val)]
                            ),
                        )
                        if token_counter(f"{pair_prefix}\n{pair_line}") <= max_tokens:
                            planned_specs.append(
                                (pair_cols, [pair_line], f"Cols {c_num}-{c_num}")
                            )
                            continue

                        def _render_cell_piece(
                            piece: str,
                            cn: str = c_name,
                            pp: str = pair_prefix,
                            ref: str = active_ref,
                        ) -> str:
                            if ref:
                                return f"{pp}\nRow {r_idx}: {col0_name} = {ref} | {cn} (cont.) = {piece}"
                            return f"{pp}\nRow {r_idx}: {cn} (cont.) = {piece}"

                        cell_pieces = split_text_to_fit_budget(
                            c_val,
                            _render_cell_piece,
                            token_counter,
                            max_tokens,
                        )
                        for piece in cell_pieces:
                            line_txt = (
                                f"Row {r_idx}: {col0_name} = {active_ref} | {c_name} (cont.) = {piece}"
                                if active_ref
                                else f"Row {r_idx}: {c_name} (cont.) = {piece}"
                            )
                            planned_specs.append(
                                (
                                    pair_cols,
                                    [line_txt],
                                    f"Cols {c_num}-{c_num} cont.",
                                )
                            )

        _flush_active_rows()

    total_parts = max(1, len(planned_specs))
    canonical_path = [table.title, table.section_heading, table.table_title]
    is_multi = total_parts > 1
    chunks: List[DocumentChunk] = []

    for part_idx, (cols_for_chunk, row_lines, col_note) in enumerate(
        planned_specs, start=1
    ):
        part_tag = (
            f"Part {part_idx}/{total_parts} ({col_note})"
            if col_note
            else f"Part {part_idx}/{total_parts}"
        )
        header_prefix = _build_table_header_prefix(
            table, cols_for_chunk, part_tag, token_counter, max_tokens
        )
        content = (
            f"{header_prefix}\n" + "\n".join(row_lines) if row_lines else header_prefix
        )
        chunks.append(
            DocumentChunk(
                chunk_id=generate_chunk_id(),
                document_id=table.document_id,
                org_id=table.org_id,
                access_level=table.access_level,
                chunk_index=part_idx - 1,
                title=table.title,
                content=content,
                heading_path=canonical_path,
                token_count_est=estimate_tokens(content),
                content_hash=compute_content_hash(content),
                chunking_version=DEFAULT_CHUNKING_VERSION,
                category=category,
                source=source,
                is_oversized=is_multi,
                is_split_item=is_multi,
            )
        )

    return chunks
