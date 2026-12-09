"""Privacy-aware text normalization and demo PII masking.

NOTE: Because this is a portfolio prototype running on synthetic data, this module
demonstrates privacy-aware handling and audit logging. It is NOT certified or
proven safe for production processing of real personal or government data.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple


@dataclass
class RedactionRecord:
    pattern_type: str
    replacement: str
    count: int


@dataclass
class PrivacyCleanupResult:
    original_text: str
    cleaned_text: str
    redactions: List[RedactionRecord] = field(default_factory=list)
    normalizations: List[str] = field(default_factory=list)

    @property
    def total_redactions(self) -> int:
        return sum(r.count for r in self.redactions)

    def to_dict(self) -> Dict[str, object]:
        return {
            "cleaned_text": self.cleaned_text,
            "total_redactions": self.total_redactions,
            "redactions": [asdict(r) for r in self.redactions],
            "normalizations": list(self.normalizations),
        }


# Ordered intentionally: more specific labeled/structured identifiers first,
# then generic numeric/contact patterns.
_REDACTION_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL_REDACTED]",
    ),
    (
        "pan_identifier",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        "[PAN_REDACTED]",
    ),
    (
        "labeled_service_or_ppo_id",
        re.compile(
            r"(?i)\b(?:ppo|sparsh|service|army|regt\.?|account|a/c|echs\s*card|ticket|ref(?:erence)?)(?:\s*(?:no\.?|id|number))?\s*[:#-]?\s*(?=[A-Z0-9/-]*\d)[A-Z0-9/-]{5,20}\b"
        ),
        "[ID_REDACTED]",
    ),
    (
        "sample_bracket_id",
        re.compile(r"\[(?:CASE|SYN|REF|TICKET|ID)[-_]?\d+\]", re.IGNORECASE),
        "[SAMPLE_ID_REMOVED]",
    ),
    (
        "aadhaar_like_12_digit",
        re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b"),
        "[GOV_ID_REDACTED]",
    ),
    (
        "phone_number",
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?|\d{5}[\s-]?)\d{5,7}(?!\d)"),
        "[PHONE_REDACTED]",
    ),
    (
        "long_numeric_identifier",
        re.compile(r"\b\d{8,16}\b"),
        "[NUMERIC_ID_REDACTED]",
    ),
    (
        "explicit_name_phrase",
        re.compile(
            r"\b((?i:my\s+name\s+is|name\s*[:=]|applicant\s*[:=]|signed\s*[:=]))\s+([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2})"
        ),
        r"\1 [NAME_REDACTED]",
    ),
]


def _normalize_text(text: str) -> Tuple[str, List[str]]:
    changes: List[str] = []
    normalized = unicodedata.normalize("NFKC", text)
    if normalized != text:
        changes.append("Unicode NFKC normalization")

    # Replace smart quotes and dashes with ASCII equivalents
    quote_fixed = (
        normalized.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    if quote_fixed != normalized:
        changes.append("Standardized smart quotes and dashes")
    normalized = quote_fixed

    # Collapse excessive whitespace / newlines
    ws_fixed = re.sub(r"\s+", " ", normalized).strip()
    if ws_fixed != normalized:
        changes.append("Collapsed irregular whitespace and line breaks")

    return ws_fixed, changes


def clean_and_mask_text(raw_text: str, keep_original: bool = True) -> PrivacyCleanupResult:
    """Normalize formatting and mask obvious PII/identifier patterns in demo input."""
    text = raw_text or ""
    normalized, normalizations = _normalize_text(text)

    working = normalized
    redactions: List[RedactionRecord] = []

    for pattern_type, regex, replacement in _REDACTION_RULES:
        working, count = regex.subn(replacement, working)
        if count > 0:
            # Show readable replacement tag in audit log
            display_tag = replacement.replace(r"\1 ", "")
            redactions.append(
                RedactionRecord(
                    pattern_type=pattern_type,
                    replacement=display_tag,
                    count=count,
                )
            )

    # Final whitespace cleanup in case replacements created double spaces
    working = re.sub(r"\s+", " ", working).strip()

    return PrivacyCleanupResult(
        original_text=text if keep_original else "",
        cleaned_text=working,
        redactions=redactions,
        normalizations=normalizations,
    )
