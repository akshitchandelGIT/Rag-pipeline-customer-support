"""Document ingestion pipeline integrating PDF extraction, M3 chunking, M5 embeddings & M6 storage.

Stage 3 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§5, §6A.3–§6A.5)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-09..FR-14, §8, §9)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import psycopg

from src.rag.chunking.engine import ChunkingEngine
from src.rag.chunking.models import (
    DEFAULT_CHUNKING_VERSION,
    DocumentChunk,
    FrontmatterMetadata,
    compute_content_hash,
    estimate_tokens,
    generate_chunk_id,
)
from src.rag.chunking.parser import parse_sections
from src.rag.embeddings.client import BaseEmbeddingClient
from src.rag.embeddings.models import EmbeddedChunk, EmbeddingConfig
from src.rag.embeddings.pipeline import EmbeddingPipeline
from src.rag.ingestion.exceptions import IngestionValidationError
from src.rag.ingestion.models import (
    DEFAULT_EMBED_MAX_TOKENS,
    ExtractedPdfDocument,
    ExtractedProseBlock,
    IngestionConfig,
    NormalizedTable,
)
from src.rag.ingestion.pdf_extractor import BasePdfExtractor, PdfPlumberExtractor
from src.rag.ingestion.table_normalizer import (
    chunk_normalized_table,
    split_text_to_fit_budget,
    stitch_multipage_tables,
)
from src.rag.storage.store import PgVectorStore

_RAW_ATX_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(?P<body>.+?)\s*#*\s*$")
_RAW_FENCE_RE = re.compile(r"^\s{0,3}(?:```+|~~~+)")
_RAW_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_M3_CONT_MARKER_RE = re.compile(r"^\[Continuation:[^\n]+\]\s*")
_SUBSECTION_NUMBERED_RE = re.compile(r"^\d+\.\d+(?:\.\d+)*\.?\s+\S+")
_LIST_START_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_END_RE = re.compile(r"""[.!?:;)"'\]»]\s*$""")


def sanitize_prose_for_m3(text: str) -> str:#Cleans Markdown formatting so the chunking parser handles text correctly.
    """Neutralize raw Markdown structural triggers so M3 never drops H4+ or mis-parses pipes."""
    out_lines: List[str] = []
    for line in text.splitlines():
        hd_match = _RAW_ATX_HEADING_RE.match(line)
        if hd_match:
            body = hd_match.group("body").strip()
            out_lines.append(f"**{body}**" if body else "")
            continue
        if _RAW_FENCE_RE.match(line):
            out_lines.append(f"[code] {line.lstrip()}")
            continue
        if _RAW_PIPE_ROW_RE.match(line):
            out_lines.append(f"- {line.lstrip()}")
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def _is_table_chunk(chunk: DocumentChunk) -> bool:
    text = (chunk.content or "").strip()
    first_line = text.splitlines()[0] if text else ""
    return "| Type: table" in first_line or "\nTableID:" in text


def _is_heading_only_chunk(chunk: DocumentChunk) -> bool:
    """Return True when a prose chunk contains only a standalone section heading with no body."""
    if _is_table_chunk(chunk):
        return False
    text = (chunk.content or "").strip()
    if text.startswith("[Document:"):
        _, _, rest = text.partition("\n")
        body = rest.strip()
    else:
        body = text
    if not body:
        return True
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if len(lines) != 1 or len(lines[0]) > 120:
        return False
    line = lines[0]
    raw_heading_path = getattr(chunk, "heading_path", None)
    if isinstance(raw_heading_path, (list, tuple)):
        heading_parts = [str(part).strip() for part in raw_heading_path if str(part).strip()]
        if heading_parts and line == heading_parts[-1]:
            return True
    elif isinstance(raw_heading_path, str):
        heading_path = raw_heading_path.strip()
        if heading_path and (line == heading_path or heading_path.endswith(f"> {line}")):
            return True
    return len(line.split()) <= 8 and not line.endswith((".", "!", "?"))


def _merge_heading_only_chunks(chunks: List[DocumentChunk]) -> List[DocumentChunk]:
    """Drop or merge standalone heading-only chunks into the following content chunk."""
    if len(chunks) <= 1:
        return chunks
    merged: List[DocumentChunk] = []
    pending_headings: List[str] = []
    for chunk in chunks:
        if _is_heading_only_chunk(chunk):
            text = (chunk.content or "").strip()
            body = text.partition("\n")[2].strip() if text.startswith("[Document:") else text
            if body:
                pending_headings.append(body)
            continue
        if pending_headings:
            # Table chunks already carry the section heading in their breadcrumb header;
            # only prepend to prose chunks that don't already contain the heading.
            if not _is_table_chunk(chunk):
                text = chunk.content or ""
                if text.startswith("[Document:"):
                    header, _, rest = text.partition("\n")
                    body = rest.lstrip("\n")
                    missing = [h for h in pending_headings if h not in body]
                    if missing:
                        new_content = f"{header}\n\n" + "\n".join(missing) + f"\n\n{body}"
                        chunk = replace(chunk, content=new_content)
                else:
                    missing = [h for h in pending_headings if h not in text]
                    if missing:
                        chunk = replace(chunk, content="\n".join(missing) + f"\n\n{text}")
            pending_headings.clear()
        merged.append(chunk)
    return merged if merged else chunks


def _trim_breadcrumb(breadcrumb: str, token_counter, max_tokens: int) -> str:#Shortens document information if it uses too many tokens.
    """Ensure [Document: ...] breadcrumb never consumes the full WordPiece budget."""
    cap = max(32, max_tokens // 3)
    if token_counter(breadcrumb) <= cap:
        return breadcrumb
    inner = breadcrumb
    if inner.startswith("[Document: ") and inner.endswith("]"):
        inner = inner[len("[Document: ") : -1]
    while len(inner) > 24 and token_counter(f"[Document: {inner}...]") > cap:
        inner = inner[: max(20, len(inner) * 3 // 4)].rstrip()
    return f"[Document: {inner}...]"


def ensure_chunks_within_token_budget(#Checks that no chunk exceeds the embedding model's token limit.
    chunks: Sequence[DocumentChunk],
    embedding_client: BaseEmbeddingClient,
    *,
    max_tokens: int = DEFAULT_EMBED_MAX_TOKENS,
    overlap_tokens: int = 0,
    prose_max_tokens: Optional[int] = None,
) -> List[DocumentChunk]:
    """Enforce WordPiece token ceiling on every chunk with optional Level-2 prose overlap (never on tables)."""
    if isinstance(overlap_tokens, bool) or overlap_tokens < 0:
        raise IngestionValidationError("overlap_tokens must be >= 0")

    effective_prose_max = (
        min(max_tokens, prose_max_tokens)
        if prose_max_tokens is not None
        else max_tokens
    )
    validated: List[DocumentChunk] = []

    for chunk in chunks:
        is_table = "| Type: table" in chunk.content
        active_cap = max_tokens if is_table else effective_prose_max
        active_overlap = 0 if is_table else overlap_tokens

        if embedding_client.count_tokens(chunk.content) <= active_cap:
            validated.append(chunk)
            continue

        lines = chunk.content.split("\n\n", 1)
        if len(lines) == 2 and lines[0].startswith("[Document: "):
            breadcrumb = _trim_breadcrumb(
                lines[0].strip(), embedding_client.count_tokens, active_cap
            )
            body = lines[1].strip()
        else:
            breadcrumb = _trim_breadcrumb(
                f"[Document: {chunk.title} > Overview]",
                embedding_client.count_tokens,
                active_cap,
            )
            body = chunk.content.strip()

        body = _M3_CONT_MARKER_RE.sub("", body).strip()
        if not body:
            body = chunk.content.strip()

        pieces = split_text_to_fit_budget(
            body,
            lambda piece, bc=breadcrumb: f"{bc}\n\n{piece}",
            embedding_client.count_tokens,
            active_cap,
            overlap_tokens=active_overlap,
        )
        for piece in pieces:
            new_content = f"{breadcrumb}\n\n{piece}"
            validated.append(
                DocumentChunk(
                    chunk_id=generate_chunk_id(),
                    document_id=chunk.document_id,
                    org_id=chunk.org_id,
                    access_level=chunk.access_level,
                    chunk_index=0,
                    title=chunk.title,
                    content=new_content,
                    heading_path=list(chunk.heading_path),
                    token_count_est=estimate_tokens(new_content),
                    content_hash=compute_content_hash(new_content),
                    chunking_version=DEFAULT_CHUNKING_VERSION,
                    category=chunk.category,
                    source=chunk.source,
                    is_oversized=True,
                    is_split_item=True,
                )
            )

    return validated


@dataclass(frozen=True)
class IngestionPipelineResult:
    """Summary and outputs of a complete Stage 3 ingestion run."""

    document_id: str
    org_id: str
    page_count: int
    table_count: int
    chunk_count: int
    chunks: Tuple[DocumentChunk, ...]
    embedded_chunks: Tuple[EmbeddedChunk, ...]


def _strip_leading_heading(text: str, heading: str) -> str:
    """Remove duplicated leading section heading line from a prose block."""
    cleaned = text.strip()
    if not cleaned or not heading:
        return cleaned
    lines = cleaned.splitlines()
    first = lines[0].replace("#", "").strip()
    if first == heading.strip():
        return "\n".join(lines[1:]).strip()
    return cleaned


def _format_page_span(pages: Set[int]) -> Optional[str]:
    if not pages:
        return None
    p_min, p_max = min(pages), max(pages)
    return f"(Page {p_min})" if p_min == p_max else f"(Pages {p_min}-{p_max})"


class DocumentIngestionPipeline:
    """Orchestrates extraction -> M3 prose + table chunking -> M5 embedding -> M6 storage."""

    def __init__(
        self,
        embedding_client: BaseEmbeddingClient,
        store: PgVectorStore,
        *,
        extractor: Optional[BasePdfExtractor] = None,
        config: Optional[IngestionConfig] = None,
    ) -> None:
        self.config = config or IngestionConfig()
        self.embedding_client = embedding_client
        self.store = store
        self.extractor = extractor or PdfPlumberExtractor(self.config)
        self.embedding_pipeline = EmbeddingPipeline(
            client=embedding_client,
            config=EmbeddingConfig(max_seq_length=self.config.embed_max_tokens),
        )

    def _chunk_prose_segment(#Converts extracted PDF text sections into chunks.
        self,
        segment: Sequence[ExtractedProseBlock],
        metadata: FrontmatterMetadata,
    ) -> List[DocumentChunk]:
        """Convert one table-bounded prose run on a page into M3 DocumentChunks."""
        if not segment:
            return []

        page_num = segment[0].page_number
        md_parts: List[str] = [f"## Page {page_num}"]
        current_sub: Optional[str] = None
        for block in segment:
            sanitized_heading = block.section_heading.replace("#", "").strip()
            if (
                sanitized_heading
                and sanitized_heading != f"Page {page_num}"
                and sanitized_heading != current_sub
            ):
                md_parts.append(f"### {sanitized_heading}")
                current_sub = sanitized_heading
            cleaned_body = sanitize_prose_for_m3(block.text)
            if cleaned_body:
                md_parts.append(cleaned_body)

        prose_markdown = "\n\n".join(md_parts)
        tree = parse_sections(
            prose_markdown,
            root_title=metadata.title,
            document_id=metadata.document_id,
        )
        engine = ChunkingEngine(
            metadata=metadata,
            ceiling_tokens=self.config.prose_ceiling_tokens,
            zone2_threshold=self.config.prose_zone2_tokens,
        )
        return engine.chunk_section_tree(tree)

    def _chunk_prose_segment_v2(
        self,
        segment: Sequence[ExtractedProseBlock],
        metadata: FrontmatterMetadata,
        *,
        active_h2_heading: Optional[str],
    ) -> Tuple[List[DocumentChunk], Optional[str]]:
        """Convert a cross-page table-bounded prose run into coherent WordPiece chunks."""
        if not segment:
            return [], active_h2_heading

        # Each section entry: (level, parent_h2, heading_text, body_parts, pages_set)
        sections: List[Tuple[int, Optional[str], str, List[str], Set[int]]] = []
        current_h2: Optional[str] = active_h2_heading
        pending_doc_meta: List[str] = []

        for idx, block in enumerate(segment):
            heading = block.section_heading.replace("#", "").strip() or metadata.title
            body_raw = _strip_leading_heading(block.text, heading)
            body_clean = sanitize_prose_for_m3(body_raw) if body_raw else ""

            # Fold short document-title/owner header stub forward into the opening section
            if (
                idx == 0
                and heading == metadata.title.strip()
                and len(segment) > 1
                and len(body_clean) < 220
            ):
                if body_clean:
                    pending_doc_meta.append(body_clean)
                continue

            is_sub = bool(_SUBSECTION_NUMBERED_RE.match(heading))
            if is_sub:
                level = 3
                parent_h2 = current_h2
            else:
                level = 2
                parent_h2 = heading
                current_h2 = heading

            # Coalesce consecutive blocks belonging to the exact same section across page breaks
            if (
                sections
                and sections[-1][0] == level
                and sections[-1][1] == parent_h2
                and sections[-1][2] == heading
            ):
                sections[-1][4].add(block.page_number)
                if body_clean:
                    prev_parts = sections[-1][3]
                    if (
                        prev_parts
                        and not _SENTENCE_END_RE.search(prev_parts[-1])
                        and not _LIST_START_RE.match(body_clean)
                    ):
                        prev_parts[-1] = f"{prev_parts[-1].rstrip()} {body_clean.lstrip()}"
                    else:
                        prev_parts.append(body_clean)
                continue

            body_parts: List[str] = []
            if pending_doc_meta:
                body_parts.extend(pending_doc_meta)
                pending_doc_meta.clear()
            if body_clean:
                body_parts.append(body_clean)
            sections.append((level, parent_h2, heading, body_parts, {block.page_number}))

        if pending_doc_meta and not sections:
            sections.append((2, metadata.title, metadata.title, pending_doc_meta, {segment[0].page_number}))

        # Drop empty standalone sections whose body is empty AND that have no following H3 child
        filtered_sections: List[Tuple[int, Optional[str], str, List[str], Set[int]]] = []
        for i, sec in enumerate(sections):
            lvl, ph2, hd, parts, pgs = sec
            if not parts:
                has_child_h3 = (
                    lvl == 2
                    and i + 1 < len(sections)
                    and sections[i + 1][0] == 3
                    and sections[i + 1][1] == hd
                )
                if not has_child_h3:
                    continue
            filtered_sections.append(sec)

        if not filtered_sections:
            return [], current_h2

        md_parts: List[str] = []
        section_page_markers: Dict[Tuple[str, ...], str] = {}
        h2_pages: Dict[str, Set[int]] = {}
        emitted_h2: Set[str] = set()

        for lvl, ph2, hd, parts, pgs in filtered_sections:
            if lvl == 2:
                emitted_h2.add(hd)
                md_parts.append(f"## {hd}")
                h2_pages.setdefault(hd, set()).update(pgs)
                marker = _format_page_span(pgs)
                if marker:
                    section_page_markers[(metadata.title, hd)] = marker
            else:
                if ph2 and ph2 not in emitted_h2:
                    md_parts.append(f"## {ph2}")
                    emitted_h2.add(ph2)
                md_parts.append(f"### {hd}")
                if ph2:
                    h2_pages.setdefault(ph2, set()).update(pgs)
                    marker = _format_page_span(pgs)
                    if marker:
                        section_page_markers[(metadata.title, ph2, hd)] = marker
                else:
                    marker = _format_page_span(pgs)
                    if marker:
                        section_page_markers[(metadata.title, hd)] = marker
            for part in parts:
                md_parts.append(part)

        for ph2, pgs in h2_pages.items():
            marker = _format_page_span(pgs)
            if marker:
                section_page_markers.setdefault((metadata.title, ph2), marker)

        prose_markdown = "\n\n".join(md_parts)
        tree = parse_sections(
            prose_markdown,
            root_title=metadata.title,
            document_id=metadata.document_id,
        )
        # When Level-2 window delegation is explicit (level2_window_tokens set or prose_overlap_tokens > 0),
        # keep coherent prose sections intact in Level 1 so Level 2 performs windowing + overlap cleanly.
        delegate_level2 = (
            self.config.level2_window_tokens is not None
            or self.config.prose_overlap_tokens > 0
        )
        if delegate_level2:
            l1_ceiling = 100_000
            l1_zone2 = 100_000
        else:
            # Exp 5 default: Level-1 ceiling aligned cleanly just below the 256-token WordPiece budget
            l1_ceiling = max(
                self.config.prose_ceiling_tokens,
                min(235, max(32, self.config.embed_max_tokens - 21)),
            )
            l1_zone2 = l1_ceiling
        engine = ChunkingEngine(
            metadata=metadata,
            ceiling_tokens=l1_ceiling,
            zone2_threshold=l1_zone2,
            token_counter=self.embedding_client.count_tokens,
            coalesce_small_h3=True,
            small_h3_min_tokens=80,
            section_page_markers=section_page_markers,
        )
        return engine.chunk_section_tree(tree), current_h2

    def _build_chunks_v2(
        self,
        extracted_doc: ExtractedPdfDocument,
        *,
        metadata: FrontmatterMetadata,
        normalized_tables: Tuple[NormalizedTable, ...],
        category: Optional[str],
        source: Optional[str],
    ) -> List[DocumentChunk]:
        """Build cross-page structure-aware prose and table chunks."""
        doc_events: List[Tuple[Tuple[int, float, float, int], str, Any]] = []
        for page in extracted_doc.pages:
            for p_block in page.prose_blocks:
                doc_events.append(
                    (
                        (p_block.page_number, p_block.y_top, p_block.x_left, p_block.block_seq),
                        "prose",
                        p_block,
                    )
                )
            for tbl in page.tables:
                doc_events.append(
                    (
                        (tbl.page_number, tbl.y_top, tbl.x_left, tbl.block_seq),
                        "table",
                        tbl,
                    )
                )
        doc_events.sort(key=lambda item: item[0])

        sortable_items: List[Tuple[Tuple[int, float, float, int, int], DocumentChunk]] = []
        active_run: List[ExtractedProseBlock] = []
        active_h2: Optional[str] = None

        def _flush_run(incoming_table_heading: Optional[str] = None) -> None:
            nonlocal active_h2
            if not active_run:
                return
            if incoming_table_heading:
                # Track heading hierarchy even if we omit the empty pre-table stub
                while active_run:
                    tail = active_run[-1]
                    tail_hd = tail.section_heading.replace("#", "").strip()
                    if (
                        tail_hd == incoming_table_heading.replace("#", "").strip()
                        and not _strip_leading_heading(tail.text, tail_hd)
                    ):
                        if not _SUBSECTION_NUMBERED_RE.match(tail_hd):
                            active_h2 = tail_hd
                        active_run.pop()
                    else:
                        break
            if not active_run:
                return
            anchor = active_run[0]
            run_chunks, active_h2 = self._chunk_prose_segment_v2(
                active_run, metadata, active_h2_heading=active_h2
            )
            for sub_idx, chunk in enumerate(run_chunks):
                sortable_items.append(
                    (
                        (
                            anchor.page_number,
                            anchor.y_top,
                            anchor.x_left,
                            anchor.block_seq,
                            sub_idx,
                        ),
                        chunk,
                    )
                )
            active_run.clear()

        for _key, kind, payload in doc_events:
            if kind == "prose":
                active_run.append(payload)
            else:
                _flush_run(incoming_table_heading=payload.section_heading)
        _flush_run()

        for table in normalized_tables:
            tbl_chunks = chunk_normalized_table(
                table,
                token_counter=self.embedding_client.count_tokens,
                max_tokens=self.config.embed_max_tokens,
                source=source,
                category=category,
            )
            for sub_idx, chunk in enumerate(tbl_chunks):
                sortable_items.append(
                    (
                        (
                            table.page_start,
                            table.y_top,
                            table.x_left,
                            table.block_seq,
                            sub_idx,
                        ),
                        chunk,
                    )
                )

        sortable_items.sort(key=lambda item: item[0])
        return [chunk for _, chunk in sortable_items]

    def build_chunks(#	Builds chunks from PDF text and tables, then checks their token limits.
        self,
        extracted_doc: ExtractedPdfDocument,
        *,
        document_id: str,
        org_id: str,
        access_level: str,
        title: str,
        category: Optional[str] = None,
        source: Optional[str] = None,
    ) -> Tuple[List[DocumentChunk], Tuple[NormalizedTable, ...]]:
        """Produce WordPiece-verified DocumentChunks interleaved in reading order."""
        metadata = FrontmatterMetadata(
            document_id=document_id,
            org_id=org_id,
            access_level=access_level,
            title=title,
            category=category,
            source=source,
        )
        normalized_tables = stitch_multipage_tables(
            extracted_doc,
            document_id=document_id,
            org_id=org_id,
            access_level=access_level,
            title=title,
        )

        if self.config.structure_aware_v2:
            ordered_chunks = self._build_chunks_v2(
                extracted_doc,
                metadata=metadata,
                normalized_tables=normalized_tables,
                category=category,
                source=source,
            )
        else:
            # Legacy per-page prose segmentation preserved for M9 baseline compatibility
            sortable_items: List[Tuple[Tuple[int, float, float, int, int], DocumentChunk]] = []

            for page in extracted_doc.pages:
                # Ordered events within this page determine where tables split prose runs
                page_events: List[Tuple[int, str, Optional[ExtractedProseBlock]]] = []
                for p_block in page.prose_blocks:
                    page_events.append((p_block.block_seq, "prose", p_block))
                for tbl in page.tables:
                    page_events.append((tbl.block_seq, "table", None))
                page_events.sort(key=lambda item: item[0])

                active_run: List[ExtractedProseBlock] = []

                def _emit_run() -> None:
                    if not active_run:
                        return
                    anchor = active_run[0]
                    run_chunks = self._chunk_prose_segment(active_run, metadata)
                    for sub_idx, chunk in enumerate(run_chunks):
                        sortable_items.append(
                            (
                                (
                                    anchor.page_number,
                                    anchor.y_top,
                                    anchor.x_left,
                                    anchor.block_seq,
                                    sub_idx,
                                ),
                                chunk,
                            )
                        )
                    active_run.clear()

                for _seq, kind, payload in page_events:
                    if kind == "prose" and payload is not None:
                        active_run.append(payload)
                    else:
                        _emit_run()
                _emit_run()

            for table in normalized_tables:
                tbl_chunks = chunk_normalized_table(
                    table,
                    token_counter=self.embedding_client.count_tokens,
                    max_tokens=self.config.embed_max_tokens,
                    source=source,
                    category=category,
                )
                for sub_idx, chunk in enumerate(tbl_chunks):
                    sortable_items.append(
                        (
                            (
                                table.page_start,
                                table.y_top,
                                table.x_left,
                                table.block_seq,
                                sub_idx,
                            ),
                            chunk,
                        )
                    )

            sortable_items.sort(key=lambda item: item[0])
            ordered_chunks = [chunk for _, chunk in sortable_items]

        ordered_chunks = _merge_heading_only_chunks(ordered_chunks)

        delegate_level2 = self.config.structure_aware_v2 and (
            self.config.level2_window_tokens is not None
            or self.config.prose_overlap_tokens > 0
        )
        prose_cap = (
            min(
                self.config.embed_max_tokens,
                self.config.level2_window_tokens or self.config.embed_max_tokens,
            )
            if delegate_level2
            else None
        )
        guarded_chunks = ensure_chunks_within_token_budget(
            ordered_chunks,
            self.embedding_client,
            max_tokens=self.config.embed_max_tokens,
            overlap_tokens=(
                self.config.prose_overlap_tokens if self.config.structure_aware_v2 else 0
            ),
            prose_max_tokens=prose_cap,
        )
        if not guarded_chunks:
            raise IngestionValidationError(
                "PDF ingestion produced zero chunks; refusing empty document replacement."
            )

        final_chunks: List[DocumentChunk] = []
        for idx, chunk in enumerate(guarded_chunks):
            final_chunks.append(
                replace(
                    chunk,
                    chunk_id=generate_chunk_id(),
                    chunk_index=idx,
                    token_count_est=estimate_tokens(chunk.content),
                    content_hash=compute_content_hash(chunk.content),
                )
            )

        for idx, chunk in enumerate(final_chunks):
            actual_tokens = self.embedding_client.count_tokens(chunk.content)
            if actual_tokens > self.config.embed_max_tokens:
                raise IngestionValidationError(
                    f"Chunk {idx} exceeds WordPiece token budget ({actual_tokens} > {self.config.embed_max_tokens})."
                )

        return final_chunks, normalized_tables

    def ingest(#	Runs the complete process: extraction → chunking → embedding → storage.
        self,
        source_pdf: Union[str, Path, bytes],
        *,
        document_id: str,
        org_id: str,
        access_level: str,
        title: str,
        category: Optional[str] = None,
        source: Optional[str] = None,
        conn: Optional[psycopg.Connection] = None,
    ) -> IngestionPipelineResult:
        """Execute full extraction, chunking, embedding, and atomic M6 replacement."""
        extracted = self.extractor.extract(source_pdf)
        chunks, tables = self.build_chunks(
            extracted,
            document_id=document_id,
            org_id=org_id,
            access_level=access_level,
            title=title,
            category=category,
            source=source,
        )
        if not chunks:
            raise IngestionValidationError(
                "Cannot ingest document with zero chunks."
            )

        embedded = self.embedding_pipeline.embed_chunks(chunks)
        stored_count = self.store.replace_document_chunks(
            document_id=document_id,
            org_id=org_id,
            chunks=embedded,
            conn=conn,
        )
        return IngestionPipelineResult(
            document_id=document_id,
            org_id=org_id,
            page_count=extracted.page_count,
            table_count=len(tables),
            chunk_count=stored_count,
            chunks=tuple(chunks),
            embedded_chunks=tuple(embedded),
        )
