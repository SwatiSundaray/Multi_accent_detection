from pathlib import Path

import pytest
from pydantic import ValidationError

from models.accent_classification_models import (
    AccentClassificationRequest,
    AccentClassificationResult,
    AccentDecisionRequest,
    AccentDecisionResult,
    AccentEvidenceReference,
    AccentEvidenceValidationRequest,
    AccentEvidenceValidationResult,
    AccentHypothesis,
    AccentInputValidationRequest,
    AccentInputValidationResult,
    GeminiAccentEstimate,
    GeminiAccentEstimationRequest,
    GeminiAccentEstimationResult,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


REQUEST_ID = "agent5_test_request"

SELECTED_AUDIO_PATH = Path(
    "storage/temp/agent5_test/selected_speech.wav"
)


def _create_error(
    *,
    retryable: bool = False,
):
    """Create a valid Agent 5 error for model tests."""

    return create_accent_classification_error(
        component="test_component",
        error_code=(
            AccentClassificationErrorCode
            .INVALID_REQUEST
        ),
        message=(
            "Synthetic Agent 5 model-test error."
        ),
        user_message=(
            "The synthetic request is invalid."
        ),
        retryable=retryable,
    )


def _create_acoustic_evidence(
) -> AccentEvidenceReference:
    """Create valid acoustic evidence."""

    return AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="audio_observation",
        summary=(
            "The selected speech contains stable "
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
    """Create valid linguistic evidence."""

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
            "segment_1",
        ],
        limitations=[],
    )


def _create_hypothesis(
    *,
    accent: str = "indian_english",
    support_score: float = 0.82,
    supporting_evidence_ids: list[str] | None = None,
    conflicting_evidence_ids: list[str] | None = None,
) -> AccentHypothesis:
    """Create a valid accent hypothesis."""

    return AccentHypothesis(
        accent=accent,
        support_score=support_score,
        supporting_evidence_ids=(
            supporting_evidence_ids
            if supporting_evidence_ids is not None
            else [
                "acoustic_evidence_1",
            ]
        ),
        conflicting_evidence_ids=(
            conflicting_evidence_ids
            or []
        ),
        observations=[
            (
                "The pronunciation and timing patterns "
                "support this speech category."
            )
        ],
    )


def _create_ranked_hypotheses(
) -> list:
    """Create valid descending hypotheses."""

    return [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.82,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.55,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]


def _create_gemini_estimate(
) -> GeminiAccentEstimate:
    """Create a valid structured Gemini estimate."""

    return GeminiAccentEstimate(
        hypotheses=(
            _create_ranked_hypotheses()
        ),
        evidence_agreement="agreeing",
        acoustic_observations=[
            (
                "The audio contains stable pronunciation "
                "and rhythm patterns."
            )
        ],
        linguistic_observations=[
            (
                "The validated linguistic evidence "
                "provides secondary support."
            )
        ],
        explanation=(
            "The first hypothesis receives stronger "
            "support from the validated evidence."
        ),
        limitations=[
            (
                "Accent categories describe speech "
                "patterns and not speaker identity."
            )
        ],
    )


# ================================================================
# AccentEvidenceReference
# ================================================================


def test_accent_evidence_reference_accepts_valid_input(
) -> None:
    """A valid evidence reference should be accepted."""

    evidence = _create_acoustic_evidence()

    assert (
        evidence.evidence_id
        == "acoustic_evidence_1"
    )

    assert evidence.source == "acoustic"
    assert evidence.reliability == 0.90


def test_accent_evidence_reference_normalizes_lists(
) -> None:
    """Evidence lists should be stripped and deduplicated."""

    evidence = AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="audio_observation",
        summary="Validated acoustic evidence.",
        reliability=0.80,
        segment_ids=[
            " segment_1 ",
            "segment_1",
            "",
        ],
        limitations=[
            " Limited speech. ",
            "Limited speech.",
            "",
        ],
    )

    assert evidence.segment_ids == [
        "segment_1",
    ]

    assert evidence.limitations == [
        "Limited speech.",
    ]


@pytest.mark.parametrize(
    "reliability",
    [
        -0.01,
        1.01,
    ],
)
def test_accent_evidence_reference_rejects_invalid_reliability(
    reliability: float,
) -> None:
    """Evidence reliability must be between zero and one."""

    with pytest.raises(
        ValidationError
    ):
        AccentEvidenceReference(
            evidence_id="evidence_1",
            source="acoustic",
            evidence_type="audio",
            summary="Synthetic evidence.",
            reliability=reliability,
        )


def test_accent_evidence_reference_rejects_invalid_id(
) -> None:
    """Evidence IDs must use the configured safe pattern."""

    with pytest.raises(
        ValidationError
    ):
        AccentEvidenceReference(
            evidence_id="invalid evidence id",
            source="acoustic",
            evidence_type="audio",
            summary="Synthetic evidence.",
            reliability=0.80,
        )


# ================================================================
# AccentHypothesis
# ================================================================


def test_accent_hypothesis_accepts_valid_input(
) -> None:
    """A valid hypothesis should be accepted."""

    hypothesis = _create_hypothesis()

    assert (
        hypothesis.accent
        == "indian_english"
    )

    assert hypothesis.support_score == 0.82


@pytest.mark.parametrize(
    "support_score",
    [
        -0.01,
        1.01,
    ],
)
def test_accent_hypothesis_rejects_invalid_support_score(
    support_score: float,
) -> None:
    """Support scores must remain between zero and one."""

    with pytest.raises(
        ValidationError
    ):
        _create_hypothesis(
            support_score=support_score
        )


def test_accent_hypothesis_rejects_overlapping_evidence(
) -> None:
    """One evidence ID cannot support and conflict."""

    with pytest.raises(
        ValidationError,
        match=(
            "both supporting and conflicting"
        ),
    ):
        _create_hypothesis(
            supporting_evidence_ids=[
                "evidence_1",
            ],
            conflicting_evidence_ids=[
                "evidence_1",
            ],
        )


def test_accent_hypothesis_normalizes_string_lists(
) -> None:
    """Hypothesis lists should be stripped and deduplicated."""

    hypothesis = AccentHypothesis(
        accent="indian_english",
        support_score=0.80,
        supporting_evidence_ids=[
            " evidence_1 ",
            "evidence_1",
            "",
        ],
        conflicting_evidence_ids=[],
        observations=[
            " Observation. ",
            "Observation.",
            "",
        ],
    )

    assert (
        hypothesis.supporting_evidence_ids
        == [
            "evidence_1",
        ]
    )

    assert hypothesis.observations == [
        "Observation.",
    ]


# ================================================================
# AccentInputValidationRequest
# ================================================================


def test_input_validation_request_accepts_valid_input(
) -> None:
    """A valid Agent 5 input request should be accepted."""

    request = AccentInputValidationRequest(
        request_id=REQUEST_ID,
        parallel_join_complete=True,
        joined_evidence_ready=True,
        acoustic_analysis_status="success",
        linguistic_analysis_status="success",
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        selected_segment_ids=[
            "acoustic_segment_1",
        ],
        usable_speech_seconds=30.0,
        audio_quality_score=0.90,
        acoustic_reliability=0.85,
        speaker_status="single_speaker",
        transcription_quality_score=0.90,
        linguistic_reliability=0.70,
        available_evidence=[
            _create_acoustic_evidence(),
            _create_linguistic_evidence(),
        ],
    )

    assert request.parallel_join_complete is True
    assert request.selected_audio_path is not None


def test_input_validation_request_rejects_non_wav_path(
) -> None:
    """Selected audio must use the WAV extension."""

    with pytest.raises(
        ValidationError,
        match="WAV",
    ):
        AccentInputValidationRequest(
            request_id=REQUEST_ID,
            parallel_join_complete=True,
            joined_evidence_ready=True,
            acoustic_analysis_status="success",
            linguistic_analysis_status="success",
            selected_audio_path=Path(
                "selected_speech.mp3"
            ),
            speaker_status="single_speaker",
        )


def test_input_validation_request_rejects_duplicate_evidence_ids(
) -> None:
    """Available evidence IDs must be unique."""

    evidence = _create_acoustic_evidence()

    with pytest.raises(
        ValidationError,
        match="unique",
    ):
        AccentInputValidationRequest(
            request_id=REQUEST_ID,
            parallel_join_complete=True,
            joined_evidence_ready=True,
            acoustic_analysis_status="success",
            linguistic_analysis_status="success",
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            speaker_status="single_speaker",
            available_evidence=[
                evidence,
                evidence.model_copy(),
            ],
        )


# ================================================================
# AccentInputValidationResult
# ================================================================


def test_successful_input_validation_result_is_valid(
) -> None:
    """Successful validation requires valid audio metadata."""

    result = AccentInputValidationResult(
        status="success",
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        selected_audio_duration_seconds=30.0,
        selected_audio_sample_rate_hz=16_000,
        selected_audio_channels=1,
        validated_evidence_ids=[
            "acoustic_evidence_1",
        ],
        acoustic_evidence_ids=[
            "acoustic_evidence_1",
        ],
        linguistic_evidence_ids=[],
        linguistic_evidence_available=False,
        warnings=[],
        limitations=[],
        error=None,
    )

    assert result.status == "success"


def test_successful_input_validation_requires_audio_path(
) -> None:
    """Successful validation must return selected audio."""

    with pytest.raises(
        ValidationError,
        match="selected audio",
    ):
        AccentInputValidationResult(
            status="success",
            selected_audio_path=None,
            selected_audio_duration_seconds=30.0,
            selected_audio_sample_rate_hz=16_000,
            selected_audio_channels=1,
            acoustic_evidence_ids=[
                "acoustic_evidence_1",
            ],
        )


def test_successful_input_validation_requires_acoustic_evidence(
) -> None:
    """Successful validation requires acoustic evidence IDs."""

    with pytest.raises(
        ValidationError,
        match="acoustic evidence",
    ):
        AccentInputValidationResult(
            status="success",
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            selected_audio_duration_seconds=30.0,
            selected_audio_sample_rate_hz=16_000,
            selected_audio_channels=1,
            acoustic_evidence_ids=[],
        )


def test_insufficient_input_validation_requires_limitations(
) -> None:
    """Insufficient evidence must explain its limitations."""

    with pytest.raises(
        ValidationError,
        match="limitations",
    ):
        AccentInputValidationResult(
            status="insufficient_evidence",
            limitations=[],
            error=None,
        )


def test_terminal_input_validation_requires_error(
) -> None:
    """Terminal validation failure requires an error."""

    with pytest.raises(
        ValidationError,
        match="structured error",
    ):
        AccentInputValidationResult(
            status="terminal_failure",
            error=None,
        )


# ================================================================
# GeminiAccentEstimationRequest
# ================================================================


def test_gemini_estimation_request_accepts_valid_input(
) -> None:
    """A valid Gemini request should be accepted."""

    request = GeminiAccentEstimationRequest(
        request_id=REQUEST_ID,
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        allowed_accent_labels=[
            "american_english",
            "british_english",
            "indian_english",
            "other",
            "uncertain",
        ],
        available_evidence=[
            _create_acoustic_evidence(),
        ],
        audio_quality_score=0.90,
        acoustic_reliability=0.85,
        usable_speech_seconds=30.0,
        attempt_number=1,
    )

    assert request.attempt_number == 1


@pytest.mark.parametrize(
    "missing_label",
    [
        "other",
        "uncertain",
    ],
)
def test_gemini_request_requires_abstention_labels(
    missing_label: str,
) -> None:
    """Allowed labels must contain both abstention labels."""

    labels = [
        "american_english",
        "indian_english",
        "other",
        "uncertain",
    ]

    labels.remove(
        missing_label
    )

    with pytest.raises(
        ValidationError
    ):
        GeminiAccentEstimationRequest(
            request_id=REQUEST_ID,
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            allowed_accent_labels=labels,
            available_evidence=[
                _create_acoustic_evidence(),
            ],
            audio_quality_score=0.90,
            acoustic_reliability=0.85,
            usable_speech_seconds=30.0,
        )


def test_first_gemini_attempt_rejects_correction_feedback(
) -> None:
    """Correction feedback belongs only to the retry."""

    with pytest.raises(
        ValidationError,
        match="first Gemini attempt",
    ):
        GeminiAccentEstimationRequest(
            request_id=REQUEST_ID,
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            allowed_accent_labels=[
                "indian_english",
                "other",
                "uncertain",
            ],
            available_evidence=[
                _create_acoustic_evidence(),
            ],
            audio_quality_score=0.90,
            acoustic_reliability=0.85,
            usable_speech_seconds=30.0,
            attempt_number=1,
            correction_feedback=[
                "Correct the evidence references.",
            ],
        )


def test_second_gemini_attempt_accepts_feedback(
) -> None:
    """The second attempt may contain correction feedback."""

    request = GeminiAccentEstimationRequest(
        request_id=REQUEST_ID,
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        allowed_accent_labels=[
            "indian_english",
            "other",
            "uncertain",
        ],
        available_evidence=[
            _create_acoustic_evidence(),
        ],
        audio_quality_score=0.90,
        acoustic_reliability=0.85,
        usable_speech_seconds=30.0,
        attempt_number=2,
        correction_feedback=[
            "Correct the evidence references.",
        ],
    )

    assert request.attempt_number == 2


# ================================================================
# GeminiAccentEstimate and result
# ================================================================


def test_gemini_estimate_accepts_unique_hypotheses(
) -> None:
    """Gemini estimate should accept unique hypotheses."""

    estimate = _create_gemini_estimate()

    assert len(estimate.hypotheses) == 2


def test_gemini_estimate_rejects_duplicate_labels(
) -> None:
    """Gemini estimate must not repeat an accent label."""

    with pytest.raises(
        ValidationError,
        match="unique",
    ):
        GeminiAccentEstimate(
            hypotheses=[
                _create_hypothesis(
                    accent="indian_english",
                    support_score=0.80,
                ),
                _create_hypothesis(
                    accent="indian_english",
                    support_score=0.60,
                ),
            ],
            evidence_agreement="acoustic_only",
            explanation="Duplicate-label estimate.",
        )


def test_successful_gemini_result_requires_estimate(
) -> None:
    """A successful Gemini call requires an estimate."""

    with pytest.raises(
        ValidationError,
        match="structured estimate",
    ):
        GeminiAccentEstimationResult(
            status="success",
            model_name="gemini-2.5-flash",
            attempt_number=1,
            estimate=None,
            error=None,
        )


def test_failed_gemini_result_requires_error(
) -> None:
    """A failed Gemini result requires a structured error."""

    with pytest.raises(
        ValidationError,
        match="structured error",
    ):
        GeminiAccentEstimationResult(
            status="retryable_failure",
            model_name="gemini-2.5-flash",
            attempt_number=1,
            estimate=None,
            error=None,
        )


def test_retryable_gemini_result_accepts_error(
) -> None:
    """A retryable Gemini failure may contain an error."""

    result = GeminiAccentEstimationResult(
        status="retryable_failure",
        model_name="gemini-2.5-flash",
        attempt_number=1,
        estimate=None,
        error=_create_error(
            retryable=True
        ),
    )

    assert result.status == "retryable_failure"


# ================================================================
# AccentEvidenceValidation models
# ================================================================


def test_evidence_validation_request_accepts_valid_input(
) -> None:
    """A valid evidence-validation request should pass."""

    request = AccentEvidenceValidationRequest(
        request_id=REQUEST_ID,
        estimate=_create_gemini_estimate(),
        allowed_accent_labels=[
            "indian_english",
            "british_english",
            "other",
            "uncertain",
        ],
        available_evidence=[
            _create_acoustic_evidence(),
            _create_linguistic_evidence(),
        ],
    )

    assert len(request.available_evidence) == 2


def test_evidence_validation_request_rejects_duplicate_inventory(
) -> None:
    """Evidence-validation inventory IDs must be unique."""

    evidence = _create_acoustic_evidence()

    with pytest.raises(
        ValidationError,
        match="unique",
    ):
        AccentEvidenceValidationRequest(
            request_id=REQUEST_ID,
            estimate=_create_gemini_estimate(),
            allowed_accent_labels=[
                "indian_english",
                "british_english",
            ],
            available_evidence=[
                evidence,
                evidence.model_copy(),
            ],
        )


def test_successful_evidence_result_requires_hypotheses(
) -> None:
    """Successful evidence validation requires hypotheses."""

    with pytest.raises(
        ValidationError,
        match="validated hypotheses",
    ):
        AccentEvidenceValidationResult(
            status="success",
            validated_hypotheses=[],
            error=None,
        )


def test_retryable_evidence_result_requires_feedback(
) -> None:
    """Retryable validation requires correction feedback."""

    with pytest.raises(
        ValidationError,
        match="correction feedback",
    ):
        AccentEvidenceValidationResult(
            status="retryable_failure",
            correction_feedback=[],
            error=_create_error(
                retryable=True
            ),
        )


# ================================================================
# AccentDecisionRequest and AccentDecisionResult
# ================================================================


def test_decision_request_accepts_unique_hypotheses(
) -> None:
    """Valid decision input should be accepted."""

    request = AccentDecisionRequest(
        request_id=REQUEST_ID,
        hypotheses=(
            _create_ranked_hypotheses()
        ),
        evidence_agreement="agreeing",
        acoustic_reliability=0.90,
        linguistic_reliability=0.70,
        audio_quality_score=0.90,
        usable_speech_seconds=30.0,
        explanation=(
            "The first hypothesis has stronger support."
        ),
    )

    assert len(request.hypotheses) == 2


def test_decision_request_rejects_duplicate_labels(
) -> None:
    """Decision input cannot repeat accent labels."""

    with pytest.raises(
        ValidationError,
        match="unique",
    ):
        AccentDecisionRequest(
            request_id=REQUEST_ID,
            hypotheses=[
                _create_hypothesis(
                    accent="indian_english",
                    support_score=0.80,
                ),
                _create_hypothesis(
                    accent="indian_english",
                    support_score=0.60,
                ),
            ],
            evidence_agreement="acoustic_only",
            acoustic_reliability=0.80,
            audio_quality_score=0.80,
            usable_speech_seconds=30.0,
            explanation="Duplicate hypotheses.",
        )


def test_successful_decision_accepts_consistent_scores(
) -> None:
    """Successful decision scores must match ranking."""

    hypotheses = (
        _create_ranked_hypotheses()
    )

    result = AccentDecisionResult(
        status="success",
        predicted_accent="indian_english",
        ranked_hypotheses=hypotheses,
        top_support_score=0.82,
        second_support_score=0.55,
        top_two_margin=0.27,
        confidence_band="high",
        evidence_agreement="agreeing",
        supporting_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        conflicting_evidence_ids=[],
        requires_review=False,
        decision_reasons=[
            "The first hypothesis exceeds all thresholds.",
        ],
        limitations=[],
        error=None,
    )

    assert result.status == "success"
    assert result.top_two_margin == 0.27


def test_decision_result_rejects_incorrect_margin(
) -> None:
    """Top-two margin must match the two highest scores."""

    with pytest.raises(
        ValidationError,
        match="top_two_margin",
    ):
        AccentDecisionResult(
            status="success",
            predicted_accent="indian_english",
            ranked_hypotheses=(
                _create_ranked_hypotheses()
            ),
            top_support_score=0.82,
            second_support_score=0.55,
            top_two_margin=0.10,
            confidence_band="high",
            evidence_agreement="agreeing",
            requires_review=False,
            decision_reasons=[
                "Synthetic decision.",
            ],
        )


def test_ambiguous_decision_requires_review(
) -> None:
    """Ambiguous decisions must require review."""

    with pytest.raises(
        ValidationError,
        match="must require review",
    ):
        AccentDecisionResult(
            status="ambiguous",
            predicted_accent=None,
            ranked_hypotheses=(
                _create_ranked_hypotheses()
            ),
            top_support_score=0.82,
            second_support_score=0.55,
            top_two_margin=0.27,
            confidence_band="medium",
            evidence_agreement="mixed",
            requires_review=False,
            decision_reasons=[
                "Mixed evidence.",
            ],
        )


def test_insufficient_decision_requires_low_confidence(
) -> None:
    """Insufficient evidence must have low confidence."""

    with pytest.raises(
        ValidationError,
        match="low confidence",
    ):
        AccentDecisionResult(
            status="insufficient_evidence",
            predicted_accent=None,
            ranked_hypotheses=[],
            top_support_score=0.0,
            second_support_score=0.0,
            top_two_margin=0.0,
            confidence_band="medium",
            evidence_agreement="acoustic_only",
            requires_review=False,
            decision_reasons=[
                "Insufficient evidence.",
            ],
            limitations=[
                "Usable speech is below the minimum.",
            ],
        )


# ================================================================
# AccentClassificationRequest
# ================================================================


def test_classification_request_accepts_valid_input(
) -> None:
    """A valid Agent 5 request should be accepted."""

    request = AccentClassificationRequest(
        request_id=REQUEST_ID,
        parallel_join_complete=True,
        joined_evidence_ready=True,
        acoustic_analysis_status="success",
        linguistic_analysis_status="success",
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        selected_segment_ids=[
            "acoustic_segment_1",
        ],
        usable_speech_seconds=30.0,
        audio_quality_score=0.90,
        acoustic_reliability=0.85,
        speaker_status="single_speaker",
        transcription_quality_score=0.90,
        linguistic_reliability=0.70,
        available_evidence=[
            _create_acoustic_evidence(),
            _create_linguistic_evidence(),
        ],
    )

    assert (
        "other"
        in request.allowed_accent_labels
    )

    assert (
        "uncertain"
        in request.allowed_accent_labels
    )


def test_classification_request_rejects_duplicate_segments(
) -> None:
    """Selected segment IDs must be unique."""

    with pytest.raises(
        ValidationError,
        match="Selected segment IDs",
    ):
        AccentClassificationRequest(
            request_id=REQUEST_ID,
            parallel_join_complete=True,
            joined_evidence_ready=True,
            acoustic_analysis_status="success",
            linguistic_analysis_status="success",
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            selected_segment_ids=[
                "segment_1",
                "segment_1",
            ],
            usable_speech_seconds=30.0,
            audio_quality_score=0.90,
            acoustic_reliability=0.85,
            speaker_status="single_speaker",
        )


def test_classification_request_requires_other_label(
) -> None:
    """Agent 5 labels must include other."""

    with pytest.raises(
        ValidationError,
        match="other",
    ):
        AccentClassificationRequest(
            request_id=REQUEST_ID,
            parallel_join_complete=True,
            joined_evidence_ready=True,
            acoustic_analysis_status="success",
            linguistic_analysis_status="success",
            speaker_status="single_speaker",
            allowed_accent_labels=[
                "indian_english",
                "uncertain",
            ],
        )


# ================================================================
# AccentClassificationResult
# ================================================================


def test_successful_classification_result_is_valid(
) -> None:
    """A consistent successful Agent 5 result should pass."""

    result = AccentClassificationResult(
        status="success",
        request_id=REQUEST_ID,
        predicted_accent="indian_english",
        confidence_band="high",
        hypotheses=(
            _create_ranked_hypotheses()
        ),
        top_support_score=0.82,
        second_support_score=0.55,
        top_two_margin=0.27,
        supporting_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        conflicting_evidence_ids=[],
        acoustic_reliability=0.90,
        linguistic_reliability=0.70,
        evidence_agreement="agreeing",
        explanation=(
            "The Indian English speech-pattern category "
            "has the strongest validated support."
        ),
        requires_review=False,
        attempt_count=1,
        warnings=[],
        limitations=[],
        error=None,
    )

    assert result.status == "success"

    assert (
        result.predicted_accent
        == "indian_english"
    )


def test_successful_classification_rejects_abstention_label(
) -> None:
    """Success cannot predict other or uncertain."""

    with pytest.raises(
        ValidationError,
        match="other or uncertain",
    ):
        AccentClassificationResult(
            status="success",
            request_id=REQUEST_ID,
            predicted_accent="uncertain",
            confidence_band="high",
            hypotheses=[
                _create_hypothesis(
                    accent="uncertain",
                    support_score=0.82,
                ),
            ],
            top_support_score=0.82,
            second_support_score=0.0,
            top_two_margin=0.82,
            acoustic_reliability=0.90,
            evidence_agreement="acoustic_only",
            explanation="Uncertain result.",
            requires_review=False,
            attempt_count=1,
        )


def test_ambiguous_classification_requires_hypotheses(
) -> None:
    """Ambiguous results require ranked alternatives."""

    with pytest.raises(
        ValidationError,
        match="ranked hypotheses",
    ):
        AccentClassificationResult(
            status="ambiguous",
            request_id=REQUEST_ID,
            predicted_accent=None,
            confidence_band="medium",
            hypotheses=[],
            top_support_score=0.0,
            second_support_score=0.0,
            top_two_margin=0.0,
            acoustic_reliability=0.80,
            evidence_agreement="mixed",
            explanation="The evidence is ambiguous.",
            requires_review=True,
            attempt_count=1,
            limitations=[
                "The top hypotheses are too close.",
            ],
        )


def test_insufficient_classification_requires_limitations(
) -> None:
    """Insufficient evidence must include limitations."""

    with pytest.raises(
        ValidationError,
        match="limitations",
    ):
        AccentClassificationResult(
            status="insufficient_evidence",
            request_id=REQUEST_ID,
            predicted_accent=None,
            confidence_band="low",
            hypotheses=[],
            acoustic_reliability=0.30,
            evidence_agreement="acoustic_only",
            explanation=(
                "The evidence is insufficient."
            ),
            requires_review=False,
            attempt_count=0,
            limitations=[],
            error=None,
        )


def test_failed_classification_requires_error(
) -> None:
    """Technical Agent 5 failures require an error."""

    with pytest.raises(
        ValidationError,
        match="structured error",
    ):
        AccentClassificationResult(
            status="terminal_failure",
            request_id=REQUEST_ID,
            predicted_accent=None,
            confidence_band="low",
            hypotheses=[],
            acoustic_reliability=0.0,
            evidence_agreement="acoustic_only",
            explanation=(
                "Accent classification failed."
            ),
            requires_review=False,
            attempt_count=0,
            error=None,
        )


def test_classification_result_rejects_overlapping_final_evidence(
) -> None:
    """Final supporting and conflicting IDs cannot overlap."""

    with pytest.raises(
        ValidationError,
        match="cannot overlap",
    ):
        AccentClassificationResult(
            status="ambiguous",
            request_id=REQUEST_ID,
            predicted_accent=None,
            confidence_band="medium",
            hypotheses=(
                _create_ranked_hypotheses()
            ),
            top_support_score=0.82,
            second_support_score=0.55,
            top_two_margin=0.27,
            supporting_evidence_ids=[
                "evidence_1",
            ],
            conflicting_evidence_ids=[
                "evidence_1",
            ],
            acoustic_reliability=0.80,
            evidence_agreement="mixed",
            explanation=(
                "The evidence is ambiguous."
            ),
            requires_review=True,
            attempt_count=1,
            limitations=[
                "The modalities disagree.",
            ],
        )