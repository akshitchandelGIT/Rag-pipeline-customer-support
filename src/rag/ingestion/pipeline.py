"""Document ingestion pipeline integrating PDF extraction, M3 chunking, M5 embeddings & M6 storage.

Stage 3 deliverable grounded in:
- docs/plans/09-document-ingestion-plan.md (§5, §6A.3–§6A.5)
- docs/specs/SPEC-09-document-ingestion.md (§2.1 FR-09..FR-14, §8, §9)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import List, Optional, Sequence, Tuple, Union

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
) -> List[DocumentChunk]:
    """Enforce count_tokens(chunk.content) <= max_tokens on every chunk with zero truncation."""
    validated: List[DocumentChunk] = []

    for chunk in chunks:
        if embedding_client.count_tokens(chunk.content) <= max_tokens:
            validated.append(chunk)
            continue

        lines = chunk.content.split("\n\n", 1)
        if len(lines) == 2 and lines[0].startswith("[Document: "):
            breadcrumb = _trim_breadcrumb(
                lines[0].strip(), embedding_client.count_tokens, max_tokens
            )
            body = lines[1].strip()
        else:
            breadcrumb = _trim_breadcrumb(
                f"[Document: {chunk.title} > Overview]",
                embedding_client.count_tokens,
                max_tokens,
            )
            body = chunk.content.strip()

        body = _M3_CONT_MARKER_RE.sub("", body).strip()
        if not body:
            body = chunk.content.strip()

        pieces = split_text_to_fit_budget(
            body,
            lambda piece, bc=breadcrumb: f"{bc}\n\n{piece}",
            embedding_client.count_tokens,
            max_tokens,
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

        # Anchor each table-bounded prose run and each stitched table by reading-order key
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

        guarded_chunks = ensure_chunks_within_token_budget(
            ordered_chunks,
            self.embedding_client,
            max_tokens=self.config.embed_max_tokens,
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
