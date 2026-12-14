from __future__ import annotations

import re
from typing import Mapping

from app.generation.prompt_builder import INSUFFICIENT_EVIDENCE_RESPONSE
from app.schemas import CitationValidationInfo, SourceReference

_CITATION_GROUP_RE = re.compile(r"\[((?:S\d+(?:\s*,\s*S\d+)*))\]")
_SINGLE_SID_RE = re.compile(r"S\d+")


class CitationValidator:
    """Validates inline source citations against the retrieved context map."""

    def validate(
        self,
        answer: str,
        source_map: Mapping[str, SourceReference],
    ) -> CitationValidationInfo:
        cited_ids: list[str] = []
        for grp in _CITATION_GROUP_RE.findall(answer):
            for sid in _SINGLE_SID_RE.findall(grp):
                if sid not in cited_ids:
                    cited_ids.append(sid)

        invalid_ids = [sid for sid in cited_ids if sid not in source_map]
        is_insufficient_msg = (
            INSUFFICIENT_EVIDENCE_RESPONSE.lower() in answer.lower()
            or "do not contain sufficient information" in answer.lower()
            or "not contain enough information" in answer.lower()
        )

        if invalid_ids:
            return CitationValidationInfo(
                valid=False,
                cited_ids=cited_ids,
                invalid_ids=invalid_ids,
                supported=False,
                reason=f"Answer cited unknown source IDs: {', '.join(invalid_ids)}",
            )

        if not source_map:
            return CitationValidationInfo(
                valid=True,
                cited_ids=[],
                invalid_ids=[],
                supported=is_insufficient_msg,
                reason=None if is_insufficient_msg else "No sources were retrieved.",
            )

        if not cited_ids and not is_insufficient_msg:
            return CitationValidationInfo(
                valid=False,
                cited_ids=[],
                invalid_ids=[],
                supported=False,
                reason="Answer did not cite any [S#] source identifier.",
            )

        return CitationValidationInfo(
            valid=True,
            cited_ids=cited_ids,
            invalid_ids=[],
            supported=not is_insufficient_msg,
            reason=None,
        )
