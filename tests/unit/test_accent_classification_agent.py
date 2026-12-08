from pathlib import Path
from unittest.mock import patch

import pytest

from agents.accent_classification_agent import (
    run_accent_classification_agent,
)
from models.accent_classification_models import (
    AccentClassificationRequest,
    AccentDecisionResult,
    AccentEvidenceReference,
    AccentEvidenceValidationResult,
    AccentHypothesis,
    AccentInputValidationResult,
    GeminiAccentEstimate,
    GeminiAccentEstimationResult,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


REQUEST_ID = "accent_classification_agent_test"

SELECTED_AUDIO_PATH = Path(
    "storage/temp/agent5_test/selected_speech.wav"
)


def _create_acoustic_evidence(
) -> AccentEvidenceReference:
    """Create valid acoustic evidence."""

    return AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="pronunciation",
        summary=(
            "Validated acoustic pronunciation and "
            "prosodic evidence."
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
            "Validated secondary linguistic evidence."
        ),
        reliability=0.65,
        segment_ids=[
            "transcript_segment_1",
        ],
        limitations=[],
    )


def _create_hypotheses(
    *,
    top_score: float = 0.82,
    second_score: float = 0.55,
) -> list[AccentHypothesis]:
    """Create two valid accent hypotheses."""

    return [
        AccentHypothesis(
            accent="indian_english",
            support_score=top_score,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                (
                    "The pronunciation and timing patterns "
                    "support this speech category."
                )
            ],
        ),
        AccentHypothesis(
            accent="british_english",
            support_score=second_score,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
            conflicting_evidence_ids=[],
            observations=[
                (
                    "Some secondary linguistic evidence "
                    "supports this alternative."
                )
            ],
        ),
    ]


def _create_request(
    **overrides: object,
) -> AccentClassificationRequest:
    """Create a valid Agent 5 request."""

    request_data: dict[str, object] = {
        "request_id": REQUEST_ID,
        "parallel_join_complete": True,
        "joined_evidence_ready": True,
        "acoustic_analysis_status": "success",
        "linguistic_analysis_status": "success",
        "selected_audio_path": (
            SELECTED_AUDIO_PATH
        ),
        "selected_segment_ids": [
            "acoustic_segment_1",
        ],
        "usable_speech_seconds": 30.0,
        "audio_quality_score": 0.90,
        "acoustic_reliability": 0.85,
        "speaker_status": "single_speaker",
        "transcription_quality_score": 0.90,
        "linguistic_reliability": 0.70,
        "available_evidence": [
            _create_acoustic_evidence(),
            _create_linguistic_evidence(),
        ],
        "warnings": [],
        "limitations": [],
        "allowed_accent_labels": [
            "american_english",
            "british_english",
            "indian_english",
            "australian_english",
            "other",
            "uncertain",
        ],
    }

    request_data.update(
        overrides
    )

    return AccentClassificationRequest.model_validate(
        request_data
    )


def _create_input_success(
) -> AccentInputValidationResult:
    """Create a successful input-validation result."""

    return AccentInputValidationResult(
        status="success",
        selected_audio_path=(
            SELECTED_AUDIO_PATH
        ),
        selected_audio_duration_seconds=30.0,
        selected_audio_sample_rate_hz=16_000,
        selected_audio_channels=1,
        validated_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        acoustic_evidence_ids=[
            "acoustic_evidence_1",
        ],
        linguistic_evidence_ids=[
            "linguistic_evidence_1",
        ],
        linguistic_evidence_available=True,
        warnings=[],
        limitations=[],
        error=None,
    )


def _create_estimate(
    *,
    top_score: float = 0.82,
    second_score: float = 0.55,
    evidence_agreement: str = "agreeing",
) -> GeminiAccentEstimate:
    """Create a valid structured Gemini estimate."""

    return GeminiAccentEstimate(
        hypotheses=_create_hypotheses(
            top_score=top_score,
            second_score=second_score,
        ),
        evidence_agreement=(
            evidence_agreement
        ),
        acoustic_observations=[
            (
                "The audio contains stable pronunciation "
                "and prosodic patterns."
            )
        ],
        linguistic_observations=[
            (
                "The linguistic evidence provides "
                "secondary support."
            )
        ],
        explanation=(
            "The Indian English speech-pattern hypothesis "
            "has the strongest validated support."
        ),
        limitations=[],
    )


def _create_estimation_success(
    *,
    attempt_number: int = 1,
    estimate: GeminiAccentEstimate | None = None,
) -> GeminiAccentEstimationResult:
    """Create a successful Gemini tool result."""

    return GeminiAccentEstimationResult(
        status="success",
        model_name="gemini-2.5-flash",
        attempt_number=attempt_number,
        estimate=(
            estimate
            if estimate is not None
            else _create_estimate()
        ),
        warnings=[],
        limitations=[],
        error=None,
    )


def _create_evidence_success(
    *,
    hypotheses: list[
        AccentHypothesis
    ] | None = None,
) -> AccentEvidenceValidationResult:
    """Create a successful evidence-validation result."""

    resolved_hypotheses = (
        hypotheses
        if hypotheses is not None
        else _create_hypotheses()
    )

    return AccentEvidenceValidationResult(
        status="success",
        validated_hypotheses=(
            resolved_hypotheses
        ),
        validated_supporting_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        validated_conflicting_evidence_ids=[],
        correction_feedback=[],
        warnings=[],
        limitations=[],
        error=None,
    )


def _create_decision_success(
) -> AccentDecisionResult:
    """Create a successful deterministic decision."""

    return AccentDecisionResult(
        status="success",
        predicted_accent="indian_english",
        ranked_hypotheses=(
            _create_hypotheses()
        ),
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
            (
                "The highest-ranked hypothesis exceeds "
                "all deterministic decision thresholds."
            )
        ],
        limitations=[],
        error=None,
    )


def _create_error(
    *,
    error_code: (
        AccentClassificationErrorCode
    ) = (
        AccentClassificationErrorCode
        .ACCENT_ESTIMATION_API_FAILED
    ),
    retryable: bool,
):
    """Create a structured Agent 5 error."""

    return create_accent_classification_error(
        component="test_component",
        error_code=error_code,
        message="Synthetic Agent 5 failure.",
        user_message=(
            "Accent classification could not be completed."
        ),
        retryable=retryable,
    )


def _patch_settings():
    """Create a patch for deterministic Agent 5 settings."""

    return patch(
        "agents.accent_classification_agent.get_settings",
        return_value=type(
            "Settings",
            (),
            {
                (
                    "accent_minimum_usable_speech_seconds"
                ): 10.0,
                (
                    "accent_minimum_audio_quality_score"
                ): 0.50,
                (
                    "accent_minimum_acoustic_reliability"
                ): 0.50,
                (
                    "accent_minimum_top_support_score"
                ): 0.60,
                (
                    "accent_minimum_top_two_margin"
                ): 0.15,
                (
                    "maximum_accent_estimation_attempts"
                ): 2,
            },
        )(),
    )


def _run_successful_agent():
    """Run Agent 5 with all dependencies mocked successfully."""

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=(
                _create_estimation_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                _create_decision_success()
            ),
        ),
    ):
        return run_accent_classification_agent(
            _create_request()
        )


# ================================================================
# Successful orchestration
# ================================================================


def test_successful_agent_run_returns_classification(
) -> None:
    """A valid pipeline should return a successful result."""

    result = _run_successful_agent()

    assert result.status == "success"

    assert (
        result.predicted_accent
        == "indian_english"
    )

    assert result.confidence_band == "high"

    assert result.top_support_score == pytest.approx(
        0.82
    )

    assert (
        result.second_support_score
        == pytest.approx(
            0.55
        )
    )

    assert result.top_two_margin == pytest.approx(
        0.27
    )

    assert result.attempt_count == 1
    assert result.error is None


def test_agent_calls_tools_in_expected_order(
) -> None:
    """Agent 5 should execute validation before decision."""

    call_order: list[str] = []

    def input_side_effect(
        request,
    ) -> AccentInputValidationResult:
        del request
        call_order.append("input")
        return _create_input_success()

    def estimation_side_effect(
        request,
    ) -> GeminiAccentEstimationResult:
        del request
        call_order.append("estimation")
        return _create_estimation_success()

    def evidence_side_effect(
        request,
    ) -> AccentEvidenceValidationResult:
        del request
        call_order.append("evidence")
        return _create_evidence_success()

    def decision_side_effect(
        request,
    ) -> AccentDecisionResult:
        del request
        call_order.append("decision")
        return _create_decision_success()

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            side_effect=input_side_effect,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            side_effect=estimation_side_effect,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            side_effect=evidence_side_effect,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            side_effect=decision_side_effect,
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "success"

    assert call_order == [
        "input",
        "estimation",
        "evidence",
        "decision",
    ]


def test_agent_passes_configured_thresholds(
) -> None:
    """Central settings should be passed to deterministic tools."""

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
            ) as input_mock,
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=(
                _create_estimation_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                _create_decision_success()
            ),
        ) as decision_mock,
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "success"

    input_request = (
        input_mock.call_args.args[0]
    )

    assert (
        input_request
        .minimum_usable_speech_seconds
        == 10.0
    )

    assert (
        input_request
        .minimum_audio_quality_score
        == 0.50
    )

    assert (
        input_request
        .minimum_acoustic_reliability
        == 0.50
    )

    decision_request = (
        decision_mock.call_args.args[0]
    )

    assert (
        decision_request
        .minimum_top_support_score
        == 0.60
    )

    assert (
        decision_request
        .minimum_top_two_margin
        == 0.15
    )


# ================================================================
# Input-validation outcomes
# ================================================================


def test_insufficient_input_stops_before_gemini(
) -> None:
    """Weak input should return without calling Gemini."""

    insufficient_input = (
        AccentInputValidationResult(
            status="insufficient_evidence",
            selected_audio_path=(
                SELECTED_AUDIO_PATH
            ),
            selected_audio_duration_seconds=6.0,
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
            limitations=[
                (
                    "Usable speech is below the minimum."
                )
            ],
            error=None,
        )
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=insufficient_input,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
        ) as estimation_mock,
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.predicted_accent is None
    assert result.confidence_band == "low"
    assert result.attempt_count == 0
    assert result.error is None
    assert result.limitations

    estimation_mock.assert_not_called()


def test_terminal_input_failure_is_returned(
) -> None:
    """Broken input state should return terminal failure."""

    error = _create_error(
        error_code=(
            AccentClassificationErrorCode
            .SELECTED_AUDIO_NOT_FOUND
        ),
        retryable=False,
    )

    failed_input = AccentInputValidationResult(
        status="terminal_failure",
        selected_audio_path=None,
        selected_audio_duration_seconds=0.0,
        selected_audio_sample_rate_hz=0,
        selected_audio_channels=0,
        validated_evidence_ids=[],
        acoustic_evidence_ids=[],
        linguistic_evidence_ids=[],
        linguistic_evidence_available=False,
        warnings=[],
        limitations=[],
        error=error,
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=failed_input,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
        ) as estimation_mock,
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_NOT_FOUND"
    )

    assert result.attempt_count == 0

    estimation_mock.assert_not_called()


# ================================================================
# Gemini retry behavior
# ================================================================


def test_retryable_estimation_failure_retries_once(
) -> None:
    """A transient Gemini failure should trigger one retry."""

    retryable_error = _create_error(
        retryable=True
    )

    first_failure = GeminiAccentEstimationResult(
        status="retryable_failure",
        model_name="gemini-2.5-flash",
        attempt_number=1,
        estimate=None,
        warnings=[],
        limitations=[],
        error=retryable_error,
    )

    second_success = _create_estimation_success(
        attempt_number=2
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            side_effect=[
                first_failure,
                second_success,
            ],
        ) as estimation_mock,
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                _create_decision_success()
            ),
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "success"
    assert result.attempt_count == 2

    assert estimation_mock.call_count == 2

    second_request = (
        estimation_mock
        .call_args_list[1]
        .args[0]
    )

    assert second_request.attempt_number == 2
    assert second_request.correction_feedback


def test_retryable_evidence_failure_retries_gemini(
) -> None:
    """Invalid citations should cause one corrected Gemini retry."""

    validation_error = _create_error(
        error_code=(
            AccentClassificationErrorCode
            .INVALID_SUPPORTING_EVIDENCE_ID
        ),
        retryable=True,
    )

    first_validation = (
        AccentEvidenceValidationResult(
            status="retryable_failure",
            validated_hypotheses=[],
            validated_supporting_evidence_ids=[],
            validated_conflicting_evidence_ids=[],
            correction_feedback=[
                (
                    "Use only available evidence IDs."
                )
            ],
            warnings=[],
            limitations=[],
            error=validation_error,
        )
    )

    second_validation = (
        _create_evidence_success()
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            side_effect=[
                _create_estimation_success(
                    attempt_number=1
                ),
                _create_estimation_success(
                    attempt_number=2
                ),
            ],
        ) as estimation_mock,
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            side_effect=[
                first_validation,
                second_validation,
            ],
        ) as evidence_mock,
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                _create_decision_success()
            ),
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "success"
    assert result.attempt_count == 2

    assert estimation_mock.call_count == 2
    assert evidence_mock.call_count == 2

    corrected_request = (
        estimation_mock
        .call_args_list[1]
        .args[0]
    )

    assert corrected_request.correction_feedback == [
        "Use only available evidence IDs.",
    ]


def test_two_retryable_failures_reach_retry_limit(
) -> None:
    """Two failed Gemini attempts should return terminal failure."""

    retryable_error = _create_error(
        retryable=True
    )

    first_failure = GeminiAccentEstimationResult(
        status="retryable_failure",
        model_name="gemini-2.5-flash",
        attempt_number=1,
        estimate=None,
        warnings=[],
        limitations=[],
        error=retryable_error,
    )

    second_failure = GeminiAccentEstimationResult(
        status="retryable_failure",
        model_name="gemini-2.5-flash",
        attempt_number=2,
        estimate=None,
        warnings=[],
        limitations=[],
        error=retryable_error,
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            side_effect=[
                first_failure,
                second_failure,
            ],
        ) as estimation_mock,
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "RETRY_LIMIT_REACHED"
    )

    assert result.attempt_count == 2
    assert estimation_mock.call_count == 2


def test_terminal_estimation_failure_does_not_retry(
) -> None:
    """A non-retryable Gemini error should stop immediately."""

    terminal_error = _create_error(
        error_code=(
            AccentClassificationErrorCode
            .AUTHENTICATION_FAILED
        ),
        retryable=False,
    )

    failed_estimation = (
        GeminiAccentEstimationResult(
            status="terminal_failure",
            model_name="gemini-2.5-flash",
            attempt_number=1,
            estimate=None,
            warnings=[],
            limitations=[],
            error=terminal_error,
        )
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=failed_estimation,
        ) as estimation_mock,
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "AUTHENTICATION_FAILED"
    )

    assert result.attempt_count == 1

    estimation_mock.assert_called_once()


# ================================================================
# Decision outcomes
# ================================================================


def test_ambiguous_decision_is_returned(
) -> None:
    """An ambiguous deterministic decision should be preserved."""

    hypotheses = _create_hypotheses(
        top_score=0.71,
        second_score=0.66,
    )

    estimate = _create_estimate(
        top_score=0.71,
        second_score=0.66,
        evidence_agreement="mixed",
    )

    ambiguous_decision = AccentDecisionResult(
        status="ambiguous",
        predicted_accent=None,
        ranked_hypotheses=hypotheses,
        top_support_score=0.71,
        second_support_score=0.66,
        top_two_margin=0.05,
        confidence_band="medium",
        evidence_agreement="mixed",
        supporting_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        conflicting_evidence_ids=[],
        requires_review=True,
        decision_reasons=[
            (
                "The top two hypotheses are too close."
            )
        ],
        limitations=[
            (
                "The top-two margin is below the "
                "configured threshold."
            )
        ],
        error=None,
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=(
                _create_estimation_success(
                    estimate=estimate
                )
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success(
                    hypotheses=hypotheses
                )
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                ambiguous_decision
            ),
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None
    assert result.requires_review is True

    assert result.top_two_margin == pytest.approx(
        0.05
    )

    assert result.limitations


def test_insufficient_decision_is_returned(
) -> None:
    """A valid insufficient decision should remain controlled."""

    insufficient_decision = AccentDecisionResult(
        status="insufficient_evidence",
        predicted_accent=None,
        ranked_hypotheses=(
            _create_hypotheses()
        ),
        top_support_score=0.82,
        second_support_score=0.55,
        top_two_margin=0.27,
        confidence_band="low",
        evidence_agreement="agreeing",
        supporting_evidence_ids=[
            "acoustic_evidence_1",
            "linguistic_evidence_1",
        ],
        conflicting_evidence_ids=[],
        requires_review=False,
        decision_reasons=[
            (
                "The evidence quality is below the "
                "configured threshold."
            )
        ],
        limitations=[
            (
                "Acoustic reliability is below the "
                "configured minimum."
            )
        ],
        error=None,
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=(
                _create_estimation_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                insufficient_decision
            ),
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.predicted_accent is None
    assert result.confidence_band == "low"
    assert result.error is None
    assert result.limitations


def test_terminal_decision_failure_is_returned(
) -> None:
    """A decision-tool contract failure should be terminal."""

    error = _create_error(
        error_code=(
            AccentClassificationErrorCode
            .ACCENT_DECISION_FAILED
        ),
        retryable=False,
    )

    failed_decision = AccentDecisionResult(
        status="terminal_failure",
        predicted_accent=None,
        ranked_hypotheses=[],
        top_support_score=0.0,
        second_support_score=0.0,
        top_two_margin=0.0,
        confidence_band="low",
        evidence_agreement="acoustic_only",
        supporting_evidence_ids=[],
        conflicting_evidence_ids=[],
        requires_review=False,
        decision_reasons=[],
        limitations=[],
        error=error,
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=_create_input_success(),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=(
                _create_estimation_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=(
                _create_evidence_success()
            ),
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=failed_decision,
        ),
    ):
        result = run_accent_classification_agent(
            _create_request()
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "ACCENT_DECISION_FAILED"
    )


# ================================================================
# Diagnostics
# ================================================================


def test_agent_combines_warnings_and_limitations(
) -> None:
    """Agent 5 should preserve tool diagnostics without duplicates."""

    input_result = _create_input_success().model_copy(
        update={
            "warnings": [
                "Shared warning.",
                "Input warning.",
            ],
            "limitations": [
                "Shared limitation.",
            ],
        }
    )

    estimation_result = (
        _create_estimation_success()
        .model_copy(
            update={
                "warnings": [
                    "Shared warning.",
                    "Gemini warning.",
                ],
                "limitations": [
                    "Shared limitation.",
                    "Gemini limitation.",
                ],
            }
        )
    )

    evidence_result = (
        _create_evidence_success()
        .model_copy(
            update={
                "warnings": [
                    "Evidence warning.",
                ],
                "limitations": [
                    "Evidence limitation.",
                ],
            }
        )
    )

    with (
        _patch_settings(),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_classification_input"
            ),
            return_value=input_result,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "estimate_accent_with_gemini"
            ),
            return_value=estimation_result,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "validate_accent_estimation_evidence"
            ),
            return_value=evidence_result,
        ),
        patch(
            (
                "agents.accent_classification_agent."
                "make_accent_decision"
            ),
            return_value=(
                _create_decision_success()
            ),
        ),
    ):
        result = run_accent_classification_agent(
            _create_request(
                warnings=[
                    "Request warning.",
                ],
                limitations=[
                    "Request limitation.",
                ],
            )
        )

    assert result.warnings == [
        "Request warning.",
        "Shared warning.",
        "Input warning.",
        "Gemini warning.",
        "Evidence warning.",
    ]

    assert result.limitations == [
        "Request limitation.",
        "Shared limitation.",
        "Gemini limitation.",
        "Evidence limitation.",
    ]