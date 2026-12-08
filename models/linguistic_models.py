from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from models.error_models import (
    LinguisticAnalysisError,
)
from models.transcription_models import (
    TranscriptSegment,
)


ContentContext = Literal[
    "spontaneous",
    "interview",
    "read_speech",
    "scripted_dialogue",
    "unknown",
]


LinguisticEvidenceType = Literal[
    "vocabulary",
    "grammar",
    "regional_phrase",
    "discourse_pattern",
]


AmbiguityLevel = Literal[
    "low",
    "medium",
    "high",
]


LinguisticToolStatus = Literal[
    "success",
    "retryable_failure",
    "terminal_failure",
]


LinguisticAnalysisStatus = Literal[
    "success",
    "limited",
    "no_useful_indicators",
    "insufficient_evidence",
    "retryable_failure",
    "terminal_failure",
]


CandidateValidationStatus = Literal[
    "accepted",
    "rejected",
]


EvidenceVerificationStatus = Literal[
    "gemini_generated",
]


class LinguisticAnalysisRequest(BaseModel):
    """Input received by the Linguistic Analysis Agent."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    transcript: str = Field(
        min_length=1,
        max_length=1_000_000,
    )

    segments: list[
        TranscriptSegment
    ] = Field(
        min_length=1,
    )

    english_segment_ids: list[str] = Field(
        min_length=1,
    )

    transcription_status: Literal[
        "success",
        "limited",
    ]

    transcription_quality_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    content_context: ContentContext = "unknown"

    transcription_warnings: list[str] = Field(
        default_factory=list,
    )

    transcription_limitations: list[str] = Field(
        default_factory=list,
    )

    @field_validator(
        "english_segment_ids"
    )
    @classmethod
    def normalize_english_segment_ids(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate eligible segment IDs."""

        normalized_ids = [
            segment_id.strip()
            for segment_id in value
            if (
                isinstance(
                    segment_id,
                    str,
                )
                and segment_id.strip()
            )
        ]

        unique_ids = list(
            dict.fromkeys(
                normalized_ids
            )
        )

        if not unique_ids:
            raise ValueError(
                "At least one English segment ID is "
                "required."
            )

        return unique_ids

    @field_validator(
        "transcription_warnings",
        "transcription_limitations",
    )
    @classmethod
    def normalize_messages(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate messages."""

        return list(
            dict.fromkeys(
                message.strip()
                for message in value
                if (
                    isinstance(
                        message,
                        str,
                    )
                    and message.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_segment_references(
        self,
    ) -> "LinguisticAnalysisRequest":
        """Ensure eligible IDs exist in supplied segments."""

        available_segment_ids = {
            segment.segment_id
            for segment in self.segments
        }

        missing_segment_ids = [
            segment_id
            for segment_id
            in self.english_segment_ids
            if segment_id
            not in available_segment_ids
        ]

        if missing_segment_ids:
            raise ValueError(
                "English segment IDs are missing from "
                "the transcript segments: "
                f"{missing_segment_ids}"
            )

        return self


class LinguisticCandidate(BaseModel):
    """One transcript-grounded candidate proposed by Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    observation: str = Field(
        min_length=1,
        max_length=1000,
    )

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    suggested_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000,
    )

    is_quoted_or_scripted: bool = False

    possible_transcription_error: bool = False

    is_generic_expression: bool = False

    @field_validator(
        "suggested_varieties"
    )
    @classmethod
    def normalize_varieties(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate variety names."""

        normalized_values = [
            variety.strip()
            for variety in value
            if (
                isinstance(
                    variety,
                    str,
                )
                and variety.strip()
            )
        ]

        return list(
            dict.fromkeys(
                normalized_values
            )
        )


class LinguisticCandidateRequest(BaseModel):
    """Input for the Gemini linguistic-candidate tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    segments: list[
        TranscriptSegment
    ] = Field(
        min_length=1,
    )

    content_context: ContentContext = "unknown"

    maximum_candidates: int = Field(
        default=20,
        ge=1,
        le=100,
    )


class LinguisticCandidateResult(BaseModel):
    """Result returned by the Gemini candidate tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: LinguisticToolStatus

    provider: Literal["gemini"] = "gemini"

    model_name: str = Field(
        min_length=1,
        max_length=200,
    )

    candidates: list[
        LinguisticCandidate
    ] = Field(
        default_factory=list,
    )

    detected_content_context: ContentContext = (
        "unknown"
    )

    context_explanation: str | None = Field(
        default=None,
        max_length=2000,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @field_validator("warnings")
    @classmethod
    def normalize_warnings(
        cls,
        value: list[str],
    ) -> list[str]:
        """Normalize and deduplicate warnings."""

        return list(
            dict.fromkeys(
                warning.strip()
                for warning in value
                if (
                    isinstance(
                        warning,
                        str,
                    )
                    and warning.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "LinguisticCandidateResult":
        """Validate successful and failed states."""

        if self.status == "success":
            if self.error is not None:
                raise ValueError(
                    "Successful candidate extraction "
                    "cannot contain an error."
                )

        elif self.error is None:
            raise ValueError(
                "Failed candidate extraction must "
                "contain a structured error."
            )

        return self


class LinguisticCandidateDiagnostic(BaseModel):
    """Deterministic processing outcome for one candidate."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    suggested_varieties: list[str] = Field(
        default_factory=list,
        max_length=20,
    )
    validation_status: CandidateValidationStatus
    transcript_reference_valid: bool = False

    reliability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    ambiguity_level: (
        AmbiguityLevel | None
    ) = None

    accepted: bool = False

    rejection_reasons: list[str] = Field(
        default_factory=list,
    )

    @field_validator(
        "suggested_varieties",
        "rejection_reasons",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate string lists."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_diagnostic_consistency(
        self,
    ) -> "LinguisticCandidateDiagnostic":
        """Validate accepted and rejected diagnostics."""

        if self.accepted:
            if (
                self.validation_status
                != "accepted"
            ):
                raise ValueError(
                    "Accepted diagnostics must have "
                    "validation_status='accepted'."
                )

            if not self.transcript_reference_valid:
                raise ValueError(
                    "Accepted diagnostics must have a "
                    "valid transcript reference."
                )

            if not self.suggested_varieties:
                raise ValueError(
                    "Accepted diagnostics must contain "
                    "at least one suggested variety."
                )

            if self.reliability is None:
                raise ValueError(
                    "Accepted diagnostics must contain "
                    "a reliability score."
                )

            if self.ambiguity_level is None:
                raise ValueError(
                    "Accepted diagnostics must contain "
                    "an ambiguity level."
                )

            if self.rejection_reasons:
                raise ValueError(
                    "Accepted diagnostics cannot contain "
                    "rejection reasons."
                )

        else:
            if (
                self.validation_status
                != "rejected"
            ):
                raise ValueError(
                    "Rejected diagnostics must have "
                    "validation_status='rejected'."
                )

            if not self.rejection_reasons:
                raise ValueError(
                    "Rejected diagnostics must explain "
                    "why the candidate was rejected."
                )

        return self

class LinguisticEvidence(BaseModel):
    """
    One accepted Gemini-generated linguistic observation.

    This is unverified secondary evidence. It is not authoritative
    source evidence and must not override primary acoustic evidence.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    evidence_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: LinguisticEvidenceType

    observation: str = Field(
        min_length=1,
        max_length=1000,
    )

    transcript_text: str = Field(
        min_length=1,
        max_length=5000,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
    )

    start_seconds: float = Field(
        ge=0.0,
    )

    end_seconds: float = Field(
        gt=0.0,
    )

    supported_varieties: list[str] = Field(
        min_length=1,
        max_length=20,
    )

    reliability: float = Field(
        ge=0.0,
        le=0.30,
    )

    ambiguity_level: AmbiguityLevel

    ambiguity_reasons: list[str] = Field(
        default_factory=list,
    )

    content_context: ContentContext

    possible_transcription_error: bool = False

    is_quoted_or_scripted: bool = False

    verification_status: EvidenceVerificationStatus = (
        "gemini_generated"
    )

    @field_validator(
        "supported_varieties",
        "ambiguity_reasons",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate string lists."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_evidence(
        self,
    ) -> "LinguisticEvidence":
        """Validate timestamps and conservative evidence rules."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "Evidence end_seconds must be greater "
                "than start_seconds."
            )

        if self.possible_transcription_error:
            raise ValueError(
                "Accepted linguistic evidence cannot "
                "be marked as a possible transcription "
                "error."
            )

        if self.is_quoted_or_scripted:
            raise ValueError(
                "Accepted linguistic evidence cannot "
                "be quoted or scripted language."
            )

        return self


class LinguisticAnalysisResult(BaseModel):
    """Final structured result returned by Agent 3."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    status: LinguisticAnalysisStatus

    request_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    candidate_diagnostics: list[
        LinguisticCandidateDiagnostic
    ] = Field(
        default_factory=list,
    )

    evidence: list[
        LinguisticEvidence
    ] = Field(
        default_factory=list,
    )

    overall_quality: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    content_context: ContentContext = "unknown"

    analyzed_segment_ids: list[str] = Field(
        default_factory=list,
    )

    candidate_count: int = Field(
        default=0,
        ge=0,
    )

    verified_candidate_count: int = Field(
        default=0,
        ge=0,
    )

    rejected_candidate_count: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )

    error: LinguisticAnalysisError | None = None

    @field_validator(
        "analyzed_segment_ids",
        "warnings",
        "limitations",
    )
    @classmethod
    def normalize_string_lists(
        cls,
        value: list[str],
    ) -> list:
        """Normalize and deduplicate string lists."""

        return list(
            dict.fromkeys(
                item.strip()
                for item in value
                if (
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                )
            )
        )

    @model_validator(mode="after")
    def validate_result_consistency(
        self,
    ) -> "LinguisticAnalysisResult":
        """Validate final Agent 3 result consistency."""

        controlled_empty_statuses = {
            "no_useful_indicators",
            "insufficient_evidence",
        }

        failed_statuses = {
            "retryable_failure",
            "terminal_failure",
        }

        if self.status == "success":
            if not self.evidence:
                raise ValueError(
                    "A successful result must contain "
                    "linguistic evidence."
                )

            if self.error is not None:
                raise ValueError(
                    "A successful result cannot contain "
                    "an error."
                )

        if self.status == "limited":
            if self.error is not None:
                raise ValueError(
                    "A limited result cannot contain an "
                    "error."
                )

            if (
                not self.evidence
                and not self.limitations
            ):
                raise ValueError(
                    "A limited result without evidence "
                    "must explain its limitations."
                )

        if self.status in controlled_empty_statuses:
            if self.error is not None:
                raise ValueError(
                    "Controlled Agent 3 outcomes cannot "
                    "contain an error."
                )

            if self.evidence:
                raise ValueError(
                    f"A {self.status} result cannot "
                    "contain accepted evidence."
                )

        if self.status in failed_statuses:
            if self.error is None:
                raise ValueError(
                    "A failed Agent 3 result must contain "
                    "a structured error."
                )

            if self.evidence:
                raise ValueError(
                    "A failed Agent 3 result cannot "
                    "contain accepted evidence."
                )

        if (
            self.verified_candidate_count
            > self.candidate_count
        ):
            raise ValueError(
                "verified_candidate_count cannot exceed "
                "candidate_count."
            )

        if (
            self.rejected_candidate_count
            > self.candidate_count
        ):
            raise ValueError(
                "rejected_candidate_count cannot exceed "
                "candidate_count."
            )

        if (
            self.verified_candidate_count
            + self.rejected_candidate_count
            != self.candidate_count
        ):
            raise ValueError(
                "verified_candidate_count plus "
                "rejected_candidate_count must equal "
                "candidate_count."
            )

        if (
            len(self.candidate_diagnostics)
            != self.candidate_count
        ):
            raise ValueError(
                "candidate_diagnostics count must equal "
                "candidate_count."
            )

        diagnostic_ids = [
            diagnostic.candidate_id
            for diagnostic
            in self.candidate_diagnostics
        ]

        if len(diagnostic_ids) != len(
            set(diagnostic_ids)
        ):
            raise ValueError(
                "Candidate diagnostic IDs must be unique."
            )

        evidence_ids = [
            evidence.evidence_id
            for evidence in self.evidence
        ]

        if len(evidence_ids) != len(
            set(evidence_ids)
        ):
            raise ValueError(
                "Linguistic evidence IDs must be unique."
            )

        accepted_diagnostic_count = sum(
            1
            for diagnostic
            in self.candidate_diagnostics
            if diagnostic.accepted
        )

        if (
            accepted_diagnostic_count
            != len(self.evidence)
        ):
            raise ValueError(
                "Accepted diagnostic count must equal "
                "the number of evidence items."
            )

        if (
            self.verified_candidate_count
            != accepted_diagnostic_count
        ):
            raise ValueError(
                "verified_candidate_count must equal "
                "the number of accepted candidates."
            )

        return self