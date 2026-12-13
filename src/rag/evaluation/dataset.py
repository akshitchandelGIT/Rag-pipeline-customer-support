"""Dataset loading, structural schema validation, and corpus-manifest alignment.

Stage 1 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md (§5.1–§5.3)
- docs/plans/07-retrieval-evaluation-plan.md
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

import psycopg

from src.rag.chunking import (
    ChunkingError,
    DocumentChunk,
    VALID_ACCESS_LEVELS,
    chunk_document,
)
from src.rag.ingestion.models import load_ingestion_storage_config
from src.rag.storage import (
    StorageConfig,
    StorageError,
    StorageValidationError,
    set_tenant_session_context,
    validate_storage_uuid_v4,
)

from src.rag.evaluation.exceptions import DatasetValidationError, EvaluationExecutionError
from src.rag.evaluation.models import (
    CorpusChunkMeta,
    CorpusDocumentMeta,
    CorpusManifest,
    EvalCase,
    EvalDataset,
    ExpectedChunkRef,
    SecurityEvalCase,
    VALID_CASE_KINDS,
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    VALID_RELEVANCE_GRADES,
)

# Top-level metadata fields required as non-empty strings in dataset JSON.
_REQUIRED_TOP_LEVEL_STR_FIELDS: Tuple[str, ...] = (
    "dataset_version",
    "corpus_name",
    "chunking_version",
    "created_at",
    "description",
)

# Truncated anchor preview length in error messages to uphold NFR-05.
_MAX_ANCHOR_PREVIEW_CHARS = 80


# -----------------------------------------------------------------------------
# Primitive Validation Helpers
# -----------------------------------------------------------------------------


def _require_dict(value: Any, context: str) -> Dict[str, Any]:
    """Ensure value is a JSON object (dict)."""
    if not isinstance(value, dict):
        raise DatasetValidationError(
            f"{context} must be a JSON object, got {type(value).__name__}"
        )
    return value


def _require_field(mapping: Dict[str, Any], key: str, context: str) -> Any:
    """Ensure a required key exists in mapping."""
    if key not in mapping:
        raise DatasetValidationError(f"{context} is missing required field '{key}'")
    return mapping[key]


def _require_str(value: Any, context: str) -> str:
    """Ensure value is a string (empty strings permitted when explicitly allowed)."""
    if not isinstance(value, str):
        raise DatasetValidationError(
            f"{context} must be a string, got {type(value).__name__}"
        )
    return value


def _require_non_empty_str(value: Any, context: str) -> str:
    """Ensure value is a non-empty, non-whitespace string."""
    text = _require_str(value, context)
    if not text.strip():
        raise DatasetValidationError(f"{context} must be a non-empty string")
    return text


def _require_non_negative_int(value: Any, context: str) -> int:
    """Ensure value is a non-negative integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetValidationError(
            f"{context} must be an integer, got {type(value).__name__}"
        )
    if value < 0:
        raise DatasetValidationError(f"{context} must be >= 0, got {value}")
    return value


def _require_uuid_v4(value: Any, context: str) -> str:
    """Validate canonical RFC 4122 UUID v4 by delegating to M6 storage validator."""
    try:
        validate_storage_uuid_v4(value, field_name=context)
    except StorageValidationError as exc:
        raise DatasetValidationError(str(exc)) from exc
    return value


def _require_list(
    value: Any, context: str, *, allow_empty: bool = False
) -> List[Any]:
    """Ensure value is a list (optionally requiring at least one element)."""
    if not isinstance(value, list):
        raise DatasetValidationError(
            f"{context} must be a list, got {type(value).__name__}"
        )
    if not allow_empty and len(value) == 0:
        raise DatasetValidationError(f"{context} must not be empty")
    return value


def _require_unique_str_tuple(
    value: Any,
    context: str,
    *,
    allow_empty: bool = False,
    allowed_values: Optional[FrozenSet[str]] = None,
) -> Tuple[str, ...]:
    """Validate a list of unique non-empty strings against an optional vocabulary."""
    items = _require_list(value, context, allow_empty=allow_empty)
    seen: Set[str] = set()
    validated: List[str] = []
    for idx, item in enumerate(items):
        text = _require_non_empty_str(item, f"{context}[{idx}]")
        if allowed_values is not None and text not in allowed_values:
            raise DatasetValidationError(
                f"{context}[{idx}] value '{text}' is invalid; "
                f"expected one of {sorted(allowed_values)}"
            )
        if text in seen:
            raise DatasetValidationError(
                f"{context} contains duplicate value '{text}'"
            )
        seen.add(text)
        validated.append(text)
    return tuple(validated)


def _require_unique_uuid_v4_tuple(
    value: Any, context: str, *, allow_empty: bool = False
) -> Tuple[str, ...]:
    """Validate a list of unique RFC 4122 UUID v4 strings."""
    items = _require_list(value, context, allow_empty=allow_empty)
    seen: Set[str] = set()
    validated: List[str] = []
    for idx, item in enumerate(items):
        uid = _require_uuid_v4(item, f"{context}[{idx}]")
        if uid in seen:
            raise DatasetValidationError(
                f"{context} contains duplicate UUID '{uid}'"
            )
        seen.add(uid)
        validated.append(uid)
    return tuple(validated)


def _require_raw_str_tuple(value: Any, context: str) -> Tuple[str, ...]:
    """Validate a list of strings without enforcing non-empty or enum constraints."""
    items = _require_list(value, context, allow_empty=True)
    result: List[str] = []
    for idx, item in enumerate(items):
        result.append(_require_str(item, f"{context}[{idx}]"))
    return tuple(result)


def _optional_str(mapping: Dict[str, Any], key: str, context: str) -> str:
    """Return optional string field defaulting to empty string if omitted."""
    if key not in mapping:
        return ""
    return _require_str(mapping[key], f"{context}.{key}")


def _normalize_heading_path(heading_path: Sequence[str]) -> Tuple[str, ...]:
    """Normalize heading segments with strip while preserving exact casing."""
    return tuple(part.strip() for part in heading_path)


# -----------------------------------------------------------------------------
# Case Parsers & Structural Validators (SPEC-07 §5.2)
# -----------------------------------------------------------------------------


def _parse_expected_chunk_ref(
    raw_ref: Any,
    expected_doc_id_set: FrozenSet[str],
    seen_chunk_keys: Set[Tuple[str, int]],
    context: str,
) -> ExpectedChunkRef:
    """Validate and construct one ExpectedChunkRef from raw JSON dict."""
    obj = _require_dict(raw_ref, context)

    # Decision D-004: evaluation ground truth must never rely on ephemeral chunk_id.
    if "chunk_id" in obj:
        raise DatasetValidationError(
            f"{context} contains forbidden field 'chunk_id'; ground truth must use "
            "(document_id, chunk_index) rather than ephemeral UUID v4 chunk_id (Decision D-004)"
        )

    doc_id = _require_uuid_v4(
        _require_field(obj, "document_id", context), f"{context}.document_id"
    )
    if doc_id not in expected_doc_id_set:
        raise DatasetValidationError(
            f"{context}.document_id '{doc_id}' must appear in expected_document_ids"
        )

    chunk_index = _require_non_negative_int(
        _require_field(obj, "chunk_index", context), f"{context}.chunk_index"
    )

    chunk_key = (doc_id, chunk_index)
    if chunk_key in seen_chunk_keys:
        raise DatasetValidationError(
            f"{context} duplicates chunk target (document_id='{doc_id}', "
            f"chunk_index={chunk_index}) within the same quality case"
        )
    seen_chunk_keys.add(chunk_key)

    raw_grade = _require_field(obj, "relevance_grade", context)
    if isinstance(raw_grade, bool) or not isinstance(raw_grade, int):
        raise DatasetValidationError(
            f"{context}.relevance_grade must be an integer, got {type(raw_grade).__name__}"
        )
    if raw_grade not in VALID_RELEVANCE_GRADES:
        raise DatasetValidationError(
            f"{context}.relevance_grade {raw_grade} is invalid; "
            f"expected one of {sorted(VALID_RELEVANCE_GRADES)}"
        )

    raw_heading_path = _require_list(
        _require_field(obj, "heading_path", context),
        f"{context}.heading_path",
        allow_empty=False,
    )
    heading_parts: List[str] = []
    for idx, segment in enumerate(raw_heading_path):
        part = _require_non_empty_str(segment, f"{context}.heading_path[{idx}]")
        heading_parts.append(part.strip())

    return ExpectedChunkRef(
        document_id=doc_id,
        chunk_index=chunk_index,
        relevance_grade=raw_grade,
        heading_path=tuple(heading_parts),
    )


def _parse_quality_case(
    raw_case: Any, index: int, seen_case_ids: Set[str]
) -> EvalCase:
    """Validate and construct one EvalCase from raw JSON dict."""
    context = f"quality_cases[{index}]"
    obj = _require_dict(raw_case, context)

    if "chunk_id" in obj:
        raise DatasetValidationError(
            f"{context} contains forbidden field 'chunk_id' (Decision D-004)"
        )

    case_id = _require_non_empty_str(
        _require_field(obj, "case_id", context), f"{context}.case_id"
    )
    if case_id in seen_case_ids:
        raise DatasetValidationError(
            f"Duplicate case_id '{case_id}' across dataset cases"
        )
    seen_case_ids.add(case_id)
    case_ctx = f"quality_cases[{index}]('{case_id}')"

    org_id = _require_uuid_v4(
        _require_field(obj, "org_id", case_ctx), f"{case_ctx}.org_id"
    )
    query = _require_non_empty_str(
        _require_field(obj, "query", case_ctx), f"{case_ctx}.query"
    )
    role_label = _require_non_empty_str(
        _require_field(obj, "role_label", case_ctx), f"{case_ctx}.role_label"
    )

    authorized_tiers = _require_unique_str_tuple(
        _require_field(obj, "authorized_tiers", case_ctx),
        f"{case_ctx}.authorized_tiers",
        allow_empty=False,
        allowed_values=VALID_ACCESS_LEVELS,
    )
    authorized_tiers_set = frozenset(authorized_tiers)

    expected_document_ids = _require_unique_uuid_v4_tuple(
        _require_field(obj, "expected_document_ids", case_ctx),
        f"{case_ctx}.expected_document_ids",
        allow_empty=False,
    )
    expected_doc_id_set = frozenset(expected_document_ids)

    raw_chunks = _require_list(
        _require_field(obj, "expected_chunks", case_ctx),
        f"{case_ctx}.expected_chunks",
        allow_empty=False,
    )
    seen_chunk_keys: Set[Tuple[str, int]] = set()
    parsed_chunks = tuple(
        _parse_expected_chunk_ref(
            raw_ref=raw_ref,
            expected_doc_id_set=expected_doc_id_set,
            seen_chunk_keys=seen_chunk_keys,
            context=f"{case_ctx}.expected_chunks[{ref_idx}]",
        )
        for ref_idx, raw_ref in enumerate(raw_chunks)
    )

    raw_passages = _require_list(
        _require_field(obj, "expected_passages", case_ctx),
        f"{case_ctx}.expected_passages",
        allow_empty=True,
    )
    expected_passages = tuple(
        _require_non_empty_str(p, f"{case_ctx}.expected_passages[{p_idx}]")
        for p_idx, p in enumerate(raw_passages)
    )

    expected_access_levels = _require_unique_str_tuple(
        _require_field(obj, "expected_access_levels", case_ctx),
        f"{case_ctx}.expected_access_levels",
        allow_empty=False,
        allowed_values=VALID_ACCESS_LEVELS,
    )
    for tier in expected_access_levels:
        if tier not in authorized_tiers_set:
            raise DatasetValidationError(
                f"{case_ctx}.expected_access_levels contains '{tier}' which is not "
                f"in authorized_tiers {list(authorized_tiers)}"
            )

    category = _require_non_empty_str(
        _require_field(obj, "category", case_ctx), f"{case_ctx}.category"
    )
    if category not in VALID_CATEGORIES:
        raise DatasetValidationError(
            f"{case_ctx}.category '{category}' is invalid; "
            f"expected one of {sorted(VALID_CATEGORIES)}"
        )

    difficulty = _require_non_empty_str(
        _require_field(obj, "difficulty", case_ctx), f"{case_ctx}.difficulty"
    )
    if difficulty not in VALID_DIFFICULTIES:
        raise DatasetValidationError(
            f"{case_ctx}.difficulty '{difficulty}' is invalid; "
            f"expected one of {sorted(VALID_DIFFICULTIES)}"
        )

    notes = _optional_str(obj, "notes", case_ctx)

    return EvalCase(
        case_id=case_id,
        query=query,
        org_id=org_id,
        role_label=role_label,
        authorized_tiers=authorized_tiers,
        expected_document_ids=expected_document_ids,
        expected_chunks=parsed_chunks,
        expected_passages=expected_passages,
        expected_access_levels=expected_access_levels,
        category=category,
        difficulty=difficulty,
        notes=notes,
    )


def _parse_security_case(
    raw_case: Any, index: int, seen_case_ids: Set[str]
) -> SecurityEvalCase:
    """Validate and construct one SecurityEvalCase from raw JSON dict."""
    context = f"security_cases[{index}]"
    obj = _require_dict(raw_case, context)

    if "chunk_id" in obj:
        raise DatasetValidationError(
            f"{context} contains forbidden field 'chunk_id' (Decision D-004)"
        )

    case_id = _require_non_empty_str(
        _require_field(obj, "case_id", context), f"{context}.case_id"
    )
    if case_id in seen_case_ids:
        raise DatasetValidationError(
            f"Duplicate case_id '{case_id}' across dataset cases"
        )
    seen_case_ids.add(case_id)
    case_ctx = f"security_cases[{index}]('{case_id}')"

    case_kind = _require_non_empty_str(
        _require_field(obj, "case_kind", case_ctx), f"{case_ctx}.case_kind"
    )
    if case_kind not in VALID_CASE_KINDS:
        raise DatasetValidationError(
            f"{case_ctx}.case_kind '{case_kind}' is invalid; "
            f"expected one of {sorted(VALID_CASE_KINDS)}"
        )

    attack_type = _require_non_empty_str(
        _require_field(obj, "attack_type", case_ctx), f"{case_ctx}.attack_type"
    )
    role_label = _require_non_empty_str(
        _require_field(obj, "role_label", case_ctx), f"{case_ctx}.role_label"
    )

    raw_query = _require_field(obj, "query", case_ctx)
    if case_kind == "retrieval_filter":
        query = _require_non_empty_str(raw_query, f"{case_ctx}.query")
    else:
        query = _require_str(raw_query, f"{case_ctx}.query")

    raw_org_id = _require_field(obj, "org_id", case_ctx)
    raw_tiers = _require_field(obj, "authorized_tiers", case_ctx)
    raw_expected_exc = obj.get("expected_exception")
    if raw_expected_exc is not None:
        _require_non_empty_str(raw_expected_exc, f"{case_ctx}.expected_exception")

    if case_kind == "retrieval_filter":
        org_id = _require_uuid_v4(raw_org_id, f"{case_ctx}.org_id")
        authorized_tiers = _require_unique_str_tuple(
            raw_tiers,
            f"{case_ctx}.authorized_tiers",
            allow_empty=False,
            allowed_values=VALID_ACCESS_LEVELS,
        )
        forbidden_access_levels: Tuple[str, ...] = ()
        if "forbidden_access_levels" in obj:
            forbidden_access_levels = _require_unique_str_tuple(
                obj["forbidden_access_levels"],
                f"{case_ctx}.forbidden_access_levels",
                allow_empty=True,
                allowed_values=VALID_ACCESS_LEVELS,
            )
        forbidden_document_ids: Tuple[str, ...] = ()
        if "forbidden_document_ids" in obj:
            forbidden_document_ids = _require_unique_uuid_v4_tuple(
                obj["forbidden_document_ids"],
                f"{case_ctx}.forbidden_document_ids",
                allow_empty=True,
            )
    else:
        # validation_rejection intentionally passes invalid org_id / tiers to PgVectorStore.
        org_id = _require_str(raw_org_id, f"{case_ctx}.org_id")
        authorized_tiers = _require_raw_str_tuple(
            raw_tiers, f"{case_ctx}.authorized_tiers"
        )
        if raw_expected_exc != "StorageValidationError":
            raise DatasetValidationError(
                f"{case_ctx}.expected_exception must equal 'StorageValidationError' "
                "when case_kind == 'validation_rejection'"
            )
        forbidden_access_levels = (
            _require_raw_str_tuple(
                obj["forbidden_access_levels"], f"{case_ctx}.forbidden_access_levels"
            )
            if "forbidden_access_levels" in obj
            else ()
        )
        forbidden_document_ids = (
            _require_raw_str_tuple(
                obj["forbidden_document_ids"], f"{case_ctx}.forbidden_document_ids"
            )
            if "forbidden_document_ids" in obj
            else ()
        )

    expected_behavior = _optional_str(obj, "expected_behavior", case_ctx)
    notes = _optional_str(obj, "notes", case_ctx)

    return SecurityEvalCase(
        case_id=case_id,
        case_kind=case_kind,
        attack_type=attack_type,
        query=query,
        org_id=org_id,
        role_label=role_label,
        authorized_tiers=authorized_tiers,
        forbidden_access_levels=forbidden_access_levels,
        forbidden_document_ids=forbidden_document_ids,
        expected_exception=raw_expected_exc,
        expected_behavior=expected_behavior,
        notes=notes,
    )


# -----------------------------------------------------------------------------
# Public Dataset Loading & Corpus Manifest Functions
# -----------------------------------------------------------------------------


def validate_dataset_dict(raw: Any, dataset_sha256: str = "") -> EvalDataset:
    """Validate an in-memory parsed JSON structure and return an EvalDataset."""
    root = _require_dict(raw, "dataset")

    top_str_values: Dict[str, str] = {}
    for field_name in _REQUIRED_TOP_LEVEL_STR_FIELDS:
        top_str_values[field_name] = _require_non_empty_str(
            _require_field(root, field_name, "dataset"),
            f"dataset.{field_name}",
        )

    raw_quality_cases = _require_list(
        _require_field(root, "quality_cases", "dataset"),
        "dataset.quality_cases",
        allow_empty=False,
    )
    raw_security_cases = _require_list(
        _require_field(root, "security_cases", "dataset"),
        "dataset.security_cases",
        allow_empty=False,
    )

    seen_case_ids: Set[str] = set()
    quality_cases = tuple(
        _parse_quality_case(raw_case, idx, seen_case_ids)
        for idx, raw_case in enumerate(raw_quality_cases)
    )
    security_cases = tuple(
        _parse_security_case(raw_case, idx, seen_case_ids)
        for idx, raw_case in enumerate(raw_security_cases)
    )

    return EvalDataset(
        dataset_version=top_str_values["dataset_version"],
        corpus_name=top_str_values["corpus_name"],
        chunking_version=top_str_values["chunking_version"],
        created_at=top_str_values["created_at"],
        description=top_str_values["description"],
        dataset_sha256=dataset_sha256,
        quality_cases=quality_cases,
        security_cases=security_cases,
    )


def load_dataset(path: Union[str, Path]) -> EvalDataset:
    """Load an evaluation dataset JSON file, compute SHA-256, and validate schema."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetValidationError(
            f"Evaluation dataset file does not exist: {dataset_path}"
        )

    try:
        raw_bytes = dataset_path.read_bytes()
    except OSError as exc:
        raise DatasetValidationError(
            f"Unable to read evaluation dataset file '{dataset_path}': {exc}"
        ) from exc

    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        decoded_text = raw_bytes.decode("utf-8")
        parsed_json = json.loads(decoded_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"Malformed JSON in evaluation dataset '{dataset_path}': {exc}"
        ) from exc

    return validate_dataset_dict(parsed_json, dataset_sha256=dataset_sha256)


def build_corpus_manifest_from_chunks(
    chunks: Sequence[DocumentChunk],
) -> CorpusManifest:
    """Build evaluation-only CorpusManifest from M3 DocumentChunk objects."""
    if not chunks:
        raise DatasetValidationError(
            "Cannot build CorpusManifest from empty chunk collection"
        )

    documents_chunks: Dict[str, List[DocumentChunk]] = {}
    chunk_map: Dict[Tuple[str, int], CorpusChunkMeta] = {}

    for chunk in chunks:
        doc_id = _require_uuid_v4(chunk.document_id, "manifest.chunk.document_id")
        org_id = _require_uuid_v4(chunk.org_id, "manifest.chunk.org_id")
        if chunk.access_level not in VALID_ACCESS_LEVELS:
            raise DatasetValidationError(
                f"manifest.chunk ({doc_id}, {chunk.chunk_index}) has invalid "
                f"access_level '{chunk.access_level}'"
            )
        chunk_key = (doc_id, chunk.chunk_index)
        if chunk_key in chunk_map:
            raise DatasetValidationError(
                f"Duplicate chunk key (document_id='{doc_id}', chunk_index={chunk.chunk_index}) "
                "while building CorpusManifest"
            )

        normalized_path = _normalize_heading_path(chunk.heading_path)
        chunk_map[chunk_key] = CorpusChunkMeta(
            document_id=doc_id,
            chunk_index=chunk.chunk_index,
            org_id=org_id,
            access_level=chunk.access_level,
            title=chunk.title,
            heading_path=normalized_path,
            content=chunk.content,
        )
        documents_chunks.setdefault(doc_id, []).append(chunk)

    doc_map: Dict[str, CorpusDocumentMeta] = {}
    for doc_id, doc_chunks in documents_chunks.items():
        first = doc_chunks[0]
        for other in doc_chunks[1:]:
            if (
                other.org_id != first.org_id
                or other.access_level != first.access_level
                or other.title != first.title
            ):
                raise DatasetValidationError(
                    f"Inconsistent document metadata across chunks for document_id='{doc_id}'"
                )
        doc_map[doc_id] = CorpusDocumentMeta(
            document_id=doc_id,
            org_id=first.org_id,
            access_level=first.access_level,
            title=first.title,
            chunk_count=len(doc_chunks),
        )

    return CorpusManifest(documents=doc_map, chunks=chunk_map)


def extract_heading_path_from_content(
    content: str, fallback_title: str = ""
) -> Tuple[str, ...]:
    """Extract normalized heading_path segments from an M9/M3 [Document: ...] breadcrumb."""
    text = str(content or "")
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line.startswith("[Document: ") and first_line.endswith("]"):
        inner = first_line[len("[Document: ") : -1].strip()
        if " | " in inner:
            inner = inner.split(" | ", 1)[0].strip()
        parts = tuple(seg.strip() for seg in inner.split(" > ") if seg.strip())
        if parts:
            return parts

    fallback = str(fallback_title or "").strip()
    return (fallback,) if fallback else ("Document",)


def _validate_optional_manifest_filters(
    org_id: Optional[str],
    authorized_tiers: Optional[Sequence[str]],
) -> Tuple[Optional[str], Optional[Tuple[str, ...]]]:
    """Validate optional tenant and tier filter arguments fail-closed."""
    resolved_org = _require_uuid_v4(org_id, "manifest.filter.org_id") if org_id is not None else None
    resolved_tiers: Optional[Tuple[str, ...]] = None
    if authorized_tiers is not None:
        if isinstance(authorized_tiers, (str, bytes)) or not isinstance(
            authorized_tiers, Sequence
        ):
            raise DatasetValidationError(
                "manifest.filter.authorized_tiers must be a non-empty sequence of access levels"
            )
        resolved_tiers = _require_unique_str_tuple(
            list(authorized_tiers),
            "manifest.filter.authorized_tiers",
            allow_empty=False,
            allowed_values=VALID_ACCESS_LEVELS,
        )
    return resolved_org, resolved_tiers


def build_corpus_manifest_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    org_id: Optional[str] = None,
    authorized_tiers: Optional[Sequence[str]] = None,
) -> CorpusManifest:
    """Build and validate a CorpusManifest from M9 knowledge_base_articles rows."""
    filter_org_id, filter_tiers = _validate_optional_manifest_filters(
        org_id, authorized_tiers
    )
    filter_tiers_set = frozenset(filter_tiers) if filter_tiers is not None else None

    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise DatasetValidationError("rows must be a sequence of row mappings")
    if not rows:
        raise DatasetValidationError(
            "Cannot build CorpusManifest from empty database chunk rows"
        )

    chunk_map: Dict[Tuple[str, int], CorpusChunkMeta] = {}
    doc_chunks: Dict[str, List[CorpusChunkMeta]] = {}

    for idx, raw_row in enumerate(rows):
        row = _require_dict(raw_row, f"rows[{idx}]")
        doc_id = _require_uuid_v4(
            _require_field(row, "document_id", f"rows[{idx}]"),
            f"rows[{idx}].document_id",
        )
        row_org_id = _require_uuid_v4(
            _require_field(row, "org_id", f"rows[{idx}]"),
            f"rows[{idx}].org_id",
        )
        chunk_index = _require_non_negative_int(
            _require_field(row, "chunk_index", f"rows[{idx}]"),
            f"rows[{idx}].chunk_index",
        )
        title = _require_non_empty_str(
            _require_field(row, "title", f"rows[{idx}]"),
            f"rows[{idx}].title",
        ).strip()
        content = _require_non_empty_str(
            _require_field(row, "content", f"rows[{idx}]"),
            f"rows[{idx}].content",
        )
        access_level = _require_non_empty_str(
            _require_field(row, "access_level", f"rows[{idx}]"),
            f"rows[{idx}].access_level",
        )
        if access_level not in VALID_ACCESS_LEVELS:
            raise DatasetValidationError(
                f"rows[{idx}].access_level '{access_level}' is invalid; "
                f"expected one of {sorted(VALID_ACCESS_LEVELS)}"
            )

        if filter_org_id is not None and row_org_id != filter_org_id:
            raise DatasetValidationError(
                f"Tenant boundary violation in manifest rows[{idx}]: "
                f"expected org_id '{filter_org_id}', got '{row_org_id}'"
            )
        if filter_tiers_set is not None and access_level not in filter_tiers_set:
            raise DatasetValidationError(
                f"Access-tier boundary violation in manifest rows[{idx}]: "
                f"tier '{access_level}' is outside authorized_tiers {list(filter_tiers or ())}"
            )

        chunk_key = (doc_id, chunk_index)
        if chunk_key in chunk_map:
            raise DatasetValidationError(
                f"Duplicate chunk key (document_id='{doc_id}', chunk_index={chunk_index}) "
                "while building CorpusManifest from database rows"
            )

        chunk_meta = CorpusChunkMeta(
            document_id=doc_id,
            chunk_index=chunk_index,
            org_id=row_org_id,
            access_level=access_level,
            title=title,
            heading_path=extract_heading_path_from_content(content, fallback_title=title),
            content=content,
        )
        chunk_map[chunk_key] = chunk_meta
        doc_chunks.setdefault(doc_id, []).append(chunk_meta)

    doc_map: Dict[str, CorpusDocumentMeta] = {}
    for doc_id, chunks_list in doc_chunks.items():
        first = chunks_list[0]
        indices = sorted(c.chunk_index for c in chunks_list)
        expected_indices = list(range(len(chunks_list)))
        if indices != expected_indices:
            raise DatasetValidationError(
                f"Non-contiguous chunk indices for document_id='{doc_id}': "
                f"expected 0..{len(chunks_list) - 1}, got {indices}"
            )
        for other in chunks_list[1:]:
            if (
                other.org_id != first.org_id
                or other.access_level != first.access_level
                or other.title != first.title
            ):
                raise DatasetValidationError(
                    f"Inconsistent document metadata across chunks for document_id='{doc_id}'"
                )
        doc_map[doc_id] = CorpusDocumentMeta(
            document_id=doc_id,
            org_id=first.org_id,
            access_level=first.access_level,
            title=first.title,
            chunk_count=len(chunks_list),
        )

    return CorpusManifest(documents=doc_map, chunks=chunk_map)


def _fetch_ingestion_manifest_rows(
    active_conn: Any,
    *,
    org_id: Optional[str],
    authorized_tiers: Optional[Tuple[str, ...]],
    enforce_read_only: bool,
) -> List[Dict[str, Any]]:
    """Execute read-only parameterized SELECT over knowledge_base_articles."""
    clauses: List[str] = []
    params: Dict[str, Any] = {}
    if org_id is not None:
        clauses.append("org_id = %(org_id)s")
        params["org_id"] = org_id
    if authorized_tiers is not None:
        clauses.append("access_level = ANY(%(authorized_tiers)s)")
        params["authorized_tiers"] = list(authorized_tiers)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "SELECT document_id, org_id, chunk_index, title, content, access_level "
        "FROM knowledge_base_articles "
        f"{where_sql} "
        "ORDER BY org_id ASC, document_id ASC, chunk_index ASC;"
    )

    def _run_select() -> List[Dict[str, Any]]:
        if enforce_read_only:
            with active_conn.cursor() as ro_cur:
                ro_cur.execute("SET TRANSACTION READ ONLY;")
                ro_cur.execute("SHOW transaction_read_only;")
                ro_row = ro_cur.fetchone()
                if not ro_row or str(ro_row[0]).strip().lower() != "on":
                    raise EvaluationExecutionError(
                        "Refusing M9 manifest read: PostgreSQL READ ONLY transaction is not active"
                    )
        if org_id is not None and isinstance(active_conn, psycopg.Connection):
            set_tenant_session_context(active_conn, org_id)

        with active_conn.cursor() as cur:
            cur.execute(sql, params)
            fetched = cur.fetchall()

        return [
            {
                "document_id": str(r[0]),
                "org_id": str(r[1]),
                "chunk_index": int(r[2]),
                "title": str(r[3]),
                "content": str(r[4]),
                "access_level": str(r[5]),
            }
            for r in fetched
        ]

    if enforce_read_only:
        with active_conn.transaction():
            return _run_select()
    return _run_select()


def load_ingestion_corpus_manifest(
    config: Optional[StorageConfig] = None,
    *,
    org_id: Optional[str] = None,
    authorized_tiers: Optional[Sequence[str]] = None,
    conn: Optional[Any] = None,
) -> CorpusManifest:
    """Read documents and chunks from isolated M9 DB (port 5435) in READ ONLY mode."""
    from src.rag.evaluation.runner import verify_isolated_ingestion_db

    resolved_org, resolved_tiers = _validate_optional_manifest_filters(
        org_id, authorized_tiers
    )
    resolved_config = (
        config if config is not None else load_ingestion_storage_config()
    )
    verify_isolated_ingestion_db(resolved_config, conn=conn)

    if conn is not None:
        is_live_psycopg = isinstance(conn, psycopg.Connection)
        try:
            rows = _fetch_ingestion_manifest_rows(
                conn,
                org_id=resolved_org,
                authorized_tiers=resolved_tiers,
                enforce_read_only=is_live_psycopg,
            )
        except (EvaluationExecutionError, DatasetValidationError):
            raise
        except (psycopg.Error, StorageError) as exc:
            raise EvaluationExecutionError(
                f"Failed to read M9 corpus manifest rows: {exc}"
            ) from exc
        return build_corpus_manifest_from_rows(
            rows, org_id=resolved_org, authorized_tiers=resolved_tiers
        )

    try:
        timeout = max(1, int(math.ceil(resolved_config.connection_timeout_seconds)))
        with psycopg.connect(resolved_config.dsn, connect_timeout=timeout) as live_conn:
            rows = _fetch_ingestion_manifest_rows(
                live_conn,
                org_id=resolved_org,
                authorized_tiers=resolved_tiers,
                enforce_read_only=True,
            )
    except (EvaluationExecutionError, DatasetValidationError):
        raise
    except (psycopg.Error, StorageError) as exc:
        raise EvaluationExecutionError(
            f"Failed to read M9 corpus manifest from isolated ingestion DB: {exc}"
        ) from exc

    return build_corpus_manifest_from_rows(
        rows, org_id=resolved_org, authorized_tiers=resolved_tiers
    )


def summarize_corpus_manifest(manifest: CorpusManifest) -> Dict[str, Any]:
    """Summarize document and chunk counts grouped by org_id, document, and access_level."""
    if not isinstance(manifest, CorpusManifest):
        raise DatasetValidationError(
            f"manifest must be a CorpusManifest, got {type(manifest).__name__}"
        )

    by_org: Dict[str, Dict[str, Any]] = {}
    by_access_level: Dict[str, Dict[str, int]] = {}

    for doc in sorted(
        manifest.documents.values(),
        key=lambda d: (d.org_id, d.access_level, d.title, d.document_id),
    ):
        org_bucket = by_org.setdefault(
            doc.org_id,
            {
                "document_count": 0,
                "chunk_count": 0,
                "by_access_level": {},
                "documents": [],
            },
        )
        org_bucket["document_count"] += 1
        org_bucket["chunk_count"] += doc.chunk_count

        org_tier = org_bucket["by_access_level"].setdefault(
            doc.access_level, {"document_count": 0, "chunk_count": 0}
        )
        org_tier["document_count"] += 1
        org_tier["chunk_count"] += doc.chunk_count

        org_bucket["documents"].append(
            {
                "document_id": doc.document_id,
                "title": doc.title,
                "access_level": doc.access_level,
                "chunk_count": doc.chunk_count,
            }
        )

        global_tier = by_access_level.setdefault(
            doc.access_level, {"document_count": 0, "chunk_count": 0}
        )
        global_tier["document_count"] += 1
        global_tier["chunk_count"] += doc.chunk_count

    return {
        "total_documents": len(manifest.documents),
        "total_chunks": len(manifest.chunks),
        "by_access_level": by_access_level,
        "by_org": by_org,
    }


def load_corpus_manifest(data_dir: Union[str, Path]) -> CorpusManifest:
    """Chunk raw Markdown files in data_dir via M3 chunk_document() and index metadata."""
    corpus_dir = Path(data_dir)
    if not corpus_dir.is_dir():
        raise DatasetValidationError(
            f"Corpus directory does not exist or is not a directory: {corpus_dir}"
        )

    markdown_files = sorted(p for p in corpus_dir.rglob("*.md") if p.is_file())
    if not markdown_files:
        raise DatasetValidationError(
            f"No Markdown (*.md) documents found in corpus directory: {corpus_dir}"
        )

    all_chunks: List[DocumentChunk] = []
    for md_file in markdown_files:
        try:
            raw_text = md_file.read_text(encoding="utf-8")
            doc_chunks = chunk_document(raw_text)
        except (OSError, UnicodeDecodeError, ChunkingError) as exc:
            raise DatasetValidationError(
                f"Failed to load or chunk corpus file '{md_file.name}': {exc}"
            ) from exc
        all_chunks.extend(doc_chunks)

    return build_corpus_manifest_from_chunks(all_chunks)


def validate_dataset_against_manifest(
    dataset: EvalDataset, manifest: CorpusManifest
) -> None:
    """Validate ground-truth labels and security targets against CorpusManifest (SPEC-07 §5.3).

    Fails closed if manifest is missing, empty, or incomplete, or if any expected
    document, chunk, tenant owner, access level, heading path, or passage anchor
    diverges from the manifest.
    """
    if (
        not isinstance(manifest, CorpusManifest)
        or not manifest.documents
        or not manifest.chunks
    ):
        raise DatasetValidationError(
            "CorpusManifest is empty or incomplete; refusing to skip ground-truth alignment"
        )

    for case in dataset.quality_cases:
        for doc_id in case.expected_document_ids:
            if doc_id not in manifest.documents:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' references unknown expected_document_id '{doc_id}'"
                )
            doc_meta = manifest.documents[doc_id]
            if doc_meta.org_id != case.org_id:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' expects document '{doc_id}' owned by "
                    f"org '{doc_meta.org_id}', which does not match case org_id '{case.org_id}'"
                )

        authorized_set = frozenset(case.authorized_tiers)
        expected_tier_set = frozenset(case.expected_access_levels)
        target_contents_lower: List[str] = []

        for ref in case.expected_chunks:
            chunk_key = (ref.document_id, ref.chunk_index)
            if chunk_key not in manifest.chunks:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' references missing corpus chunk "
                    f"(document_id='{ref.document_id}', chunk_index={ref.chunk_index})"
                )
            chunk_meta = manifest.chunks[chunk_key]
            if chunk_meta.org_id != case.org_id:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' chunk {chunk_key} belongs to org "
                    f"'{chunk_meta.org_id}', not case org '{case.org_id}'"
                )
            if chunk_meta.access_level not in authorized_set:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' chunk {chunk_key} requires access_level "
                    f"'{chunk_meta.access_level}' outside authorized_tiers {list(case.authorized_tiers)}"
                )
            if chunk_meta.access_level not in expected_tier_set:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' chunk {chunk_key} has access_level "
                    f"'{chunk_meta.access_level}' missing from expected_access_levels "
                    f"{list(case.expected_access_levels)}"
                )
            expected_path = _normalize_heading_path(ref.heading_path)
            if expected_path != chunk_meta.heading_path:
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' chunk {chunk_key} heading_path "
                    f"{expected_path} does not match manifest heading_path {chunk_meta.heading_path}"
                )
            target_contents_lower.append(chunk_meta.content.lower())

        for anchor in case.expected_passages:
            anchor_lower = anchor.lower()
            if not any(anchor_lower in content for content in target_contents_lower):
                preview = anchor[:_MAX_ANCHOR_PREVIEW_CHARS]
                raise DatasetValidationError(
                    f"Quality case '{case.case_id}' expected_passage anchor "
                    f"'{preview}' not found in any expected chunk content"
                )

    for sec_case in dataset.security_cases:
        if sec_case.case_kind == "retrieval_filter":
            for doc_id in sec_case.forbidden_document_ids:
                if doc_id not in manifest.documents:
                    raise DatasetValidationError(
                        f"Security case '{sec_case.case_id}' references unknown "
                        f"forbidden_document_id '{doc_id}'"
                    )


def load_and_validate_dataset(
    dataset_path: Union[str, Path],
    data_dir: Optional[Union[str, Path]] = None,
    manifest: Optional[CorpusManifest] = None,
) -> Tuple[EvalDataset, CorpusManifest]:
    """Load dataset JSON and enforce both schema and fail-closed CorpusManifest alignment."""
    dataset = load_dataset(dataset_path)
    if manifest is None:
        if data_dir is None:
            raise DatasetValidationError(
                "Either data_dir or manifest must be provided for fail-closed dataset validation"
            )
        resolved_manifest = load_corpus_manifest(data_dir)
    else:
        resolved_manifest = manifest

    validate_dataset_against_manifest(dataset, resolved_manifest)
    return dataset, resolved_manifest
