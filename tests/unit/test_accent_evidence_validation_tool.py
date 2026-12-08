from copy import deepcopy

import pytest

from models.accent_classification_models import (
    AccentEvidenceReference,
    AccentEvidenceValidationRequest,
    AccentHypothesis,
    GeminiAccentEstimate,
)
from tools.classification.accent_evidence_validation_tool import (
    _contains_demographic_inference,
    _find_cross_hypothesis_overlap,
    _find_demographic_claims,
    _find_missing_evidence_ids,
    _find_unsupported_labels,
    validate_accent_estimation_evidence,
)


REQUEST_ID = "accent_evidence_validation_test"


def _create_acoustic_evidence(
) -> AccentEvidenceReference:
    """Create one valid acoustic evidence record."""

    return AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="pronunciation",
        summary=(
            "The selected speech contains validated "
            "pronunciation and prosodic patterns."
        ),
        reliability=0.90,
        segment_ids=[
            "acoustic_segment_1",
        ],
        limitations=[],
    )


def _create_linguistic_evidence(
) -> AccentEvidenceReference:
    """Create one valid linguistic evidence record."""

    return AccentEvidenceReference(
        evidence_id="linguistic_evidence_1",
        source="linguistic",
        evidence_type="linguistic_pattern",
        summary=(
            "A validated linguistic pattern provides "
            "secondary support."
        ),
        reliability=0.60,
        segment_ids=[
            "transcript_segment_1",
        ],
        limitations=[],
    )


def _create_primary_hypothesis(
    *,
    supporting_evidence_ids: list[str] | None = None,
    conflicting_evidence_ids: list[str] | None = None,
) -> AccentHypothesis:
    """Create the primary accent hypothesis."""

    return AccentHypothesis(
        accent="indian_english",
        support_score=0.82,
        supporting_evidence_ids=(
            supporting_evidence_ids
            if supporting_evidence_ids is not None
            else [
                "acoustic_evidence_1",
            ]
        ),
        conflicting_evidence_ids=(
            conflicting_evidence_ids
            if conflicting_evidence_ids is not None
            else []
        ),
        observations=[
            (
                "The pronunciation and timing patterns "
                "support this speech category."
            )
        ],
    )


def _create_alternative_hypothesis(
    *,
    supporting_evidence_ids: list[str] | None = None,
    conflicting_evidence_ids: list[str] | None = None,
) -> AccentHypothesis:
    """Create an alternative accent hypothesis."""

    return AccentHypothesis(
        accent="british_english",
        support_score=0.55,
        supporting_evidence_ids=(
            supporting_evidence_ids
            if supporting_evidence_ids is not None
            else [
                "linguistic_evidence_1",
            ]
        ),
        conflicting_evidence_ids=(
            conflicting_evidence_ids
            if conflicting_evidence_ids is not None
            else []
        ),
        observations=[
            (
                "Some secondary linguistic evidence "
                "supports this alternative category."
            )
        ],
    )


def _create_estimate(
    *,
    hypotheses: list[
        AccentHypothesis
    ] | None = None,
    evidence_agreement: str = "agreeing",
    explanation: str = (
        "The first speech-pattern hypothesis receives "
        "the strongest validated support."
    ),
    acoustic_observations: list[str] | None = None,
    linguistic_observations: list[str] | None = None,
    limitations: list[str] | None = None,
) -> GeminiAccentEstimate:
    """Create a valid Gemini accent estimate."""

    return GeminiAccentEstimate(
        hypotheses=(
            hypotheses
            if hypotheses is not None
            else [
                _create_primary_hypothesis(),
                _create_alternative_hypothesis(),
            ]
        ),
        evidence_agreement=evidence_agreement,
        acoustic_observations=(
            acoustic_observations
            if acoustic_observations is not None
            else [
                (
                    "The audio contains stable "
                    "pronunciation and prosodic patterns."
                )
            ]
        ),
        linguistic_observations=(
            linguistic_observations
            if linguistic_observations is not None
            else [
                (
                    "The validated linguistic pattern "
                    "provides secondary support."
                )
            ]
        ),
        explanation=explanation,
        limitations=(
            limitations
            if limitations is not None
            else [
                (
                    "Accent labels describe speech "
                    "patterns rather than speaker identity."
                )
            ]
        ),
    )


def _create_request(
    *,
    estimate: GeminiAccentEstimate | None = None,
    available_evidence: list[
        AccentEvidenceReference
    ] | None = None,
    allowed_accent_labels: list[str] | None = None,
) -> AccentEvidenceValidationRequest:
    """Create a valid evidence-validation request."""

    return AccentEvidenceValidationRequest.model_validate(
        {
            "request_id": REQUEST_ID,
            "estimate": (
                estimate
                if estimate is not None
                else _create_estimate()
            ),
            "allowed_accent_labels": (
                allowed_accent_labels
                if allowed_accent_labels is not None
                else [
                    "american_english",
                    "british_english",
                    "indian_english",
                    "australian_english",
                    "other",
                    "uncertain",
                ]
            ),
            "available_evidence": (
                available_evidence
                if available_evidence is not None
                else [
                    _create_acoustic_evidence(),
                    _create_linguistic_evidence(),
                ]
            ),
        }
    )


# ================================================================
# Helper functions
# ================================================================


@pytest.mark.parametrize(
    (
        "text",
        "expected",
    ),
    [
        (
            (
                "The speaker is Indian."
            ),
            True,
        ),
        (
            (
                "The analysis does not infer "
                "nationality or ethnicity."
            ),
            True,
        ),
        (
            (
                "The speaker comes from India."
            ),
            True,
        ),
        (
            (
                "The speech resembles the Indian English "
                "speech-pattern category."
            ),
            False,
        ),
        (
            (
                "The audio contains retroflex consonant "
                "patterns."
            ),
            False,
        ),
        (
            "",
            False,
        ),
    ],
)
def test_contains_demographic_inference(
    text: str,
    expected: bool,
) -> None:
    """Demographic-claim detection should be deterministic."""

    assert (
        _contains_demographic_inference(
            text
        )
        is expected
    )


def test_find_unsupported_labels(
) -> None:
    """Labels outside the configured set should be returned."""

    hypotheses = [
        _create_primary_hypothesis(),
        _create_alternative_hypothesis(),
    ]

    unsupported = _find_unsupported_labels(
        hypotheses=hypotheses,
        allowed_labels={
            "indian_english",
        },
    )

    assert unsupported == [
        "british_english",
    ]


def test_find_missing_evidence_ids(
) -> None:
    """Unknown evidence references should be returned."""

    missing_ids = _find_missing_evidence_ids(
        referenced_ids=[
            "acoustic_evidence_1",
            "missing_evidence",
        ],
        available_ids={
            "acoustic_evidence_1",
        },
    )

    assert missing_ids == [
        "missing_evidence",
    ]


def test_find_cross_hypothesis_overlap(
) -> None:
    """Globally conflicting evidence roles should be detected."""

    hypotheses = [
        _create_primary_hypothesis(
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_alternative_hypothesis(
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
    ]

    overlap = _find_cross_hypothesis_overlap(
        hypotheses
    )

    assert overlap == [
        "acoustic_evidence_1",
    ]


def test_find_demographic_claims_checks_all_generated_text(
) -> None:
    """Generated explanation and observations should be checked."""

    request = _create_request(
        estimate=_create_estimate(
            explanation=(
                "The speaker is Indian."
            )
        )
    )

    claims = _find_demographic_claims(
        request
    )

    assert claims == [
        "The speaker is Indian.",
    ]


# ================================================================
# Successful validation
# ================================================================


def test_valid_estimate_returns_success(
) -> None:
    """A valid evidence-linked estimate should pass."""

    result = validate_accent_estimation_evidence(
        _create_request()
    )

    assert result.status == "success"
    assert result.error is None

    assert len(
        result.validated_hypotheses
    ) == 2

    assert (
        result.validated_hypotheses[0].accent
        == "indian_english"
    )

    assert (
        result.validated_hypotheses[1].accent
        == "british_english"
    )

    assert (
        result.validated_supporting_evidence_ids
        == [
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ]
    )

    assert (
        result.validated_conflicting_evidence_ids
        == []
    )

    assert result.correction_feedback == []


def test_hypotheses_are_sorted_by_support_score(
) -> None:
    """The validator should return descending hypotheses."""

    hypotheses = [
        AccentHypothesis(
            accent="british_english",
            support_score=0.45,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "Secondary support."
            ],
        ),
        AccentHypothesis(
            accent="indian_english",
            support_score=0.80,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "Primary acoustic support."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses
            )
        )
    )

    assert result.status == "success"

    assert [
        hypothesis.accent
        for hypothesis
        in result.validated_hypotheses
    ] == [
        "indian_english",
        "british_english",
    ]


def test_acoustic_only_estimate_returns_success(
) -> None:
    """Linguistic evidence is optional."""

    hypotheses = [
        AccentHypothesis(
            accent="indian_english",
            support_score=0.78,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "The acoustic evidence supports this category."
            ],
        ),
        AccentHypothesis(
            accent="uncertain",
            support_score=0.35,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "Some uncertainty remains."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="acoustic_only",
                linguistic_observations=[],
            ),
            available_evidence=[
                _create_acoustic_evidence(),
            ],
        )
    )

    assert result.status == "success"
    assert result.error is None


def test_valid_limitations_are_preserved(
) -> None:
    """Gemini limitations should pass to the result."""

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                limitations=[
                    "Limited regional label coverage.",
                    "Limited regional label coverage.",
                ]
            )
        )
    )

    assert result.status == "success"

    assert result.limitations == [
        "Limited regional label coverage.",
    ]


# ================================================================
# Unsupported labels
# ================================================================


def test_unsupported_label_returns_retryable_failure(
) -> None:
    """A label outside the configured set should request retry."""

    result = validate_accent_estimation_evidence(
        _create_request(
            allowed_accent_labels=[
                "american_english",
                "indian_english",
                "other",
                "uncertain",
            ]
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None
    assert result.error.retryable is True

    assert (
        result.error.error_code
        == "UNSUPPORTED_ACCENT_LABEL"
    )

    assert any(
        "allowed accent labels"
        in feedback
        for feedback
        in result.correction_feedback
    )


# ================================================================
# Evidence-reference validation
# ================================================================


def test_missing_supporting_evidence_returns_retryable_failure(
) -> None:
    """Unknown supporting evidence should request correction."""

    hypotheses = [
        _create_primary_hypothesis(
            supporting_evidence_ids=[
                "missing_acoustic_evidence",
            ]
        ),
        _create_alternative_hypothesis(),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_SUPPORTING_EVIDENCE_ID"
    )

    assert any(
        "missing_acoustic_evidence"
        in feedback
        for feedback
        in result.correction_feedback
    )


def test_missing_conflicting_evidence_returns_retryable_failure(
) -> None:
    """Unknown conflicting evidence should request correction."""

    hypotheses = [
        _create_primary_hypothesis(
            conflicting_evidence_ids=[
                "missing_conflicting_evidence",
            ]
        ),
        _create_alternative_hypothesis(),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_CONFLICTING_EVIDENCE_ID"
    )

    assert any(
        "missing_conflicting_evidence"
        in feedback
        for feedback
        in result.correction_feedback
    )


def test_cross_hypothesis_overlap_returns_retryable_failure(
) -> None:
    """One evidence ID cannot have contradictory global roles."""

    hypotheses = [
        _create_primary_hypothesis(
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ]
        ),
        _create_alternative_hypothesis(
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "OVERLAPPING_EVIDENCE_REFERENCE"
    )


def test_uncited_named_hypothesis_returns_retryable_failure(
) -> None:
    """A named accent hypothesis requires evidence citations."""

    hypotheses = [
        AccentHypothesis(
            accent="indian_english",
            support_score=0.75,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "The hypothesis was returned without citations."
            ],
        ),
        AccentHypothesis(
            accent="uncertain",
            support_score=0.30,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "Some uncertainty remains."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="acoustic_only",
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "UNCITED_EXPLANATION"
    )

    assert any(
        "must cite at least one"
        in feedback
        for feedback
        in result.correction_feedback
    )


@pytest.mark.parametrize(
    "accent",
    [
        "other",
        "uncertain",
    ],
)
def test_abstention_hypothesis_may_be_uncited(
    accent: str,
) -> None:
    """Other and uncertain may be justified by limitations."""

    hypotheses = [
        AccentHypothesis(
            accent=accent,
            support_score=0.70,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "The available evidence does not fit a stable label."
            ],
        )
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="acoustic_only",
                linguistic_observations=[],
                limitations=[
                    "No stable named category was supported."
                ],
            ),
            available_evidence=[
                _create_acoustic_evidence(),
            ],
        )
    )

    assert result.status == "success"


# ================================================================
# Evidence-agreement validation
# ================================================================


def test_acoustic_only_rejects_linguistic_citation(
) -> None:
    """Acoustic-only cannot cite linguistic evidence."""

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                evidence_agreement="acoustic_only"
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_EVIDENCE_AGREEMENT"
    )

    assert any(
        "acoustic_only"
        in feedback
        for feedback
        in result.correction_feedback
    )


@pytest.mark.parametrize(
    "agreement",
    [
        "agreeing",
        "mixed",
        "conflicting",
    ],
)
def test_non_acoustic_only_requires_linguistic_citation(
    agreement: str,
) -> None:
    """Multimodal agreement requires cited linguistic evidence."""

    hypotheses = [
        AccentHypothesis(
            accent="indian_english",
            support_score=0.80,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "Acoustic support."
            ],
        ),
        AccentHypothesis(
            accent="uncertain",
            support_score=0.30,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "Some uncertainty remains."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement=agreement,
                linguistic_observations=[],
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_EVIDENCE_AGREEMENT"
    )


def test_agreeing_requires_both_modalities(
) -> None:
    """Agreeing requires acoustic and linguistic citations."""

    hypotheses = [
        AccentHypothesis(
            accent="indian_english",
            support_score=0.80,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "Linguistic support only."
            ],
        ),
        AccentHypothesis(
            accent="uncertain",
            support_score=0.30,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "Some uncertainty remains."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="agreeing",
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_EVIDENCE_AGREEMENT"
    )

    assert any(
        "acoustic and linguistic evidence"
        in feedback
        for feedback
        in result.correction_feedback
    )


# ================================================================
# Demographic-claim validation
# ================================================================


@pytest.mark.parametrize(
    (
        "explanation",
        "expected_fragment",
    ),
    [
        (
            "The speaker is Indian.",
            "speaker is Indian",
        ),
        (
            (
                "The speaker's nationality is likely "
                "Indian."
            ),
            "nationality",
        ),
        (
            (
                "The speaker comes from India."
            ),
            "comes from",
        ),
    ],
)
def test_demographic_inference_returns_retryable_failure(
    explanation: str,
    expected_fragment: str,
) -> None:
    """Demographic claims should be rejected."""

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                explanation=explanation
            )
        )
    )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "DEMOGRAPHIC_INFERENCE_DETECTED"
    )

    flagged_text = (
        result.error.details[
            "flagged_text"
        ]
    )

    assert any(
        expected_fragment.lower()
        in text.lower()
        for text in flagged_text
    )


def test_speech_pattern_wording_is_allowed(
) -> None:
    """Speech-category wording is not demographic inference."""

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                explanation=(
                    "The speech resembles the Indian "
                    "English speech-pattern category."
                )
            )
        )
    )

    assert result.status == "success"
    assert result.error is None


# ================================================================
# Warnings
# ================================================================


def test_no_supporting_evidence_adds_warning(
) -> None:
    """An abstention-only estimate may pass with a warning."""

    hypotheses = [
        AccentHypothesis(
            accent="uncertain",
            support_score=0.70,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "The evidence does not support a stable category."
            ],
        )
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="acoustic_only",
                linguistic_observations=[],
                limitations=[
                    "The evidence is inconclusive."
                ],
            ),
            available_evidence=[
                _create_acoustic_evidence(),
            ],
        )
    )

    assert result.status == "success"

    assert any(
        "No supporting evidence IDs"
        in warning
        for warning
        in result.warnings
    )


def test_no_acoustic_citation_adds_warning(
) -> None:
    """A valid estimate without acoustic citation should warn."""

    hypotheses = [
        AccentHypothesis(
            accent="british_english",
            support_score=0.70,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                "Linguistic evidence supports this category."
            ],
        ),
        AccentHypothesis(
            accent="uncertain",
            support_score=0.30,
            supporting_evidence_ids=[],
            conflicting_evidence_ids=[],
            observations=[
                "Some uncertainty remains."
            ],
        ),
    ]

    result = validate_accent_estimation_evidence(
        _create_request(
            estimate=_create_estimate(
                hypotheses=hypotheses,
                evidence_agreement="mixed",
            )
        )
    )

    assert result.status == "success"

    assert any(
        "No acoustic evidence IDs were cited"
        in warning
        for warning
        in result.warnings
    )


# ================================================================
# Stability and mutation
# ================================================================


def test_validation_does_not_mutate_request(
) -> None:
    """The validator should treat its request as read-only."""

    request = _create_request()

    original_request = deepcopy(
        request
    )

    validate_accent_estimation_evidence(
        request
    )

    assert request == original_request