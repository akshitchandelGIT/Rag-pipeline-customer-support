"""Exception hierarchy for the M7 retrieval evaluation subsystem.

Milestone M7 deliverable grounded in:
- docs/specs/SPEC-07-retrieval-evaluation.md
- docs/plans/07-retrieval-evaluation-plan.md
"""


class EvaluationError(Exception):
    """Base exception for all retrieval evaluation subsystem errors."""


class DatasetValidationError(EvaluationError):
    """Raised when dataset JSON, schema fields, UUIDs, or corpus alignment fail."""


class EvaluationExecutionError(EvaluationError):
    """Raised when runtime evaluation prerequisites or safety checks fail."""
