import logging
from typing import Any

from pydantic import ValidationError

from models.accent_classification_models import (
    AccentClassificationRequest,
    AccentClassificationResult,
    AccentDecisionRequest,
    AccentEvidenceValidationRequest,
    AccentInputValidationRequest,
    GeminiAccentEstimationRequest,
)
from models.error_models import (
    AccentClassificationError,
    AccentClassificationErrorCode,
    create_accent_classification_error,
)
from tools.classification.accent_decision_tool import (
    make_accent_decision,
)
from tools.classification.accent_evidence_validation_tool import (
    validate_accent_estimation_evidence,
)
from tools.classification.accent_input_validation_tool import (
    validate_accent_classification_input,
)
from tools.classification.gemini_accent_estimation_tool import (
    estimate_accent_with_gemini,
)
from config.settings import get_settings

logger = logging.getLogger(__name__)


settings = get_settings()
COMPONENT_NAME = (
    "accent_classification_agent"
)
MAXIMUM_ESTIMATION_ATTEMPTS = (
    settings.maximum_accent_estimation_attempts
)


def _normalize_messages(
    *message_groups: list[str],
) -> list:
    """Normalize and deduplicate diagnostic messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if (
                isinstance(
                    message,
                    str,
                )
                and message.strip()
            )
        )
    )


def _create_failure_result(
    *,
    request_id: str,
    status: str,
    error: AccentClassificationError,
    attempt_count: int,
    warnings: list[str] | None = None,
    limitations: list[str] | None = None,
) -> AccentClassificationResult:
    """Create a controlled technical failure result."""

    resolved_status = (
        "retryable_failure"
        if status == "retryable_failure"
        else "terminal_failure"
    )

    return AccentClassificationResult(
        status=resolved_status,
        request_id=request_id,
        predicted_accent=None,
        confidence_band="low",
        hypotheses=[],
        top_support_score=0.0,
        second_support_score=0.0,
        top_two_margin=0.0,
        supporting_evidence_ids=[],
        conflicting_evidence_ids=[],
        acoustic_reliability=0.0,
        linguistic_reliability=None,
        evidence_agreement="acoustic_only",
        explanation=(
            "Accent classification could not be completed."
        ),
        requires_review=False,
        attempt_count=attempt_count,
        warnings=_normalize_messages(
            warnings or [],
        ),
        limitations=_normalize_messages(
            limitations or [],
        ),
        error=error,
    )


def _create_invalid_request_result(
    *,
    request_id: str,
    message: str,
) -> AccentClassificationResult:
    """Create a controlled invalid-request result."""

    error = create_accent_classification_error(
        component=COMPONENT_NAME,
        error_code=(
            AccentClassificationErrorCode
            .INVALID_REQUEST
        ),
        message=message,
        user_message=(
            "The accent-classification request is invalid."
        ),
        retryable=False,
    )

    return _create_failure_result(
        request_id=request_id,
        status="terminal_failure",
        error=error,
        attempt_count=0,
    )


def _create_insufficient_evidence_result(
    *,
    request: AccentClassificationRequest,
    limitations: list[str],
    warnings: list[str],
) -> AccentClassificationResult:
    """Create a controlled insufficient-evidence result."""

    resolved_limitations = _normalize_messages(
        request.limitations,
        limitations,
    )

    if not resolved_limitations:
        resolved_limitations = [
            (
                "The available evidence is insufficient "
                "for a reliable accent estimate."
            )
        ]

    return AccentClassificationResult(
        status="insufficient_evidence",
        request_id=request.request_id,
        predicted_accent=None,
        confidence_band="low",
        hypotheses=[],
        top_support_score=0.0,
        second_support_score=0.0,
        top_two_margin=0.0,
        supporting_evidence_ids=[],
        conflicting_evidence_ids=[],
        acoustic_reliability=(
            request.acoustic_reliability
        ),
        linguistic_reliability=(
            request.linguistic_reliability
        ),
        evidence_agreement="acoustic_only",
        explanation=(
            "The available audio and evidence do not "
            "support a reliable accent estimate."
        ),
        requires_review=False,
        attempt_count=0,
        warnings=_normalize_messages(
            request.warnings,
            warnings,
        ),
        limitations=resolved_limitations,
        error=None,
    )


def _create_retry_limit_result(
    *,
    request: AccentClassificationRequest,
    attempt_count: int,
    previous_error: AccentClassificationError | None,
    warnings: list[str],
    limitations: list[str],
) -> AccentClassificationResult:
    """Create a terminal result after both attempts fail."""

    error = create_accent_classification_error(
        component=COMPONENT_NAME,
        error_code=(
            AccentClassificationErrorCode
            .RETRY_LIMIT_REACHED
        ),
        message=(
            "Agent 5 could not produce a valid accent "
            f"estimate after {attempt_count} attempts."
        ),
        user_message=(
            "A valid accent estimate could not be "
            "generated."
        ),
        retryable=False,
        details={
            "attempt_count": attempt_count,
            "previous_error": (
                previous_error.model_dump(
                    mode="json"
                )
                if previous_error is not None
                else None
            ),
        },
    )

    return _create_failure_result(
        request_id=request.request_id,
        status="terminal_failure",
        error=error,
        attempt_count=attempt_count,
        warnings=warnings,
        limitations=limitations,
    )


def run_accent_classification_agent(
    request: AccentClassificationRequest,
) -> AccentClassificationResult:
    """
    Run Agent 5 accent classification.

    Processing order:

    1. Validate the Agent 5 request.
    2. Validate joined evidence and selected audio.
    3. Ask Gemini for structured accent hypotheses.
    4. Validate labels and evidence references.
    5. Retry Gemini once when output is correctable.
    6. Apply the deterministic accent decision tool.
    7. Return the final structured Agent 5 result.
    """

    logger.info(
        "Accent Classification Agent started"
    )

    try:
        validated_request = (
            AccentClassificationRequest
            .model_validate(
                request
            )
        )

    except ValidationError as exc:
        request_id = getattr(
            request,
            "request_id",
            "unknown_request",
        )

        return _create_invalid_request_result(
            request_id=str(
                request_id
            ),
            message=(
                "The Agent 5 request failed Pydantic "
                f"validation: {exc}"
            ),
        )
    settings = get_settings()
    input_validation_request = (
        AccentInputValidationRequest(
            request_id=(
                validated_request.request_id
            ),
            parallel_join_complete=(
                validated_request
                .parallel_join_complete
            ),
            joined_evidence_ready=(
                validated_request
                .joined_evidence_ready
            ),
            acoustic_analysis_status=(
                validated_request
                .acoustic_analysis_status
            ),
            linguistic_analysis_status=(
                validated_request
                .linguistic_analysis_status
            ),
            selected_audio_path=(
                validated_request
                .selected_audio_path
            ),
            selected_segment_ids=list(
                validated_request
                .selected_segment_ids
            ),
            usable_speech_seconds=(
                validated_request
                .usable_speech_seconds
            ),
            audio_quality_score=(
                validated_request
                .audio_quality_score
            ),
            acoustic_reliability=(
                validated_request
                .acoustic_reliability
            ),
            speaker_status=(
                validated_request
                .speaker_status
            ),
            transcription_quality_score=(
                validated_request
                .transcription_quality_score
            ),
            linguistic_reliability=(
                validated_request
                .linguistic_reliability
            ),
            available_evidence=list(
                validated_request
                .available_evidence
            ),
            warnings=list(
                validated_request.warnings
            ),
            limitations=list(
                validated_request.limitations
            ),
            minimum_usable_speech_seconds=(
                settings
                .accent_minimum_usable_speech_seconds
            ),
            minimum_audio_quality_score=(
                settings
                .accent_minimum_audio_quality_score
            ),
            minimum_acoustic_reliability=(
                settings
                .accent_minimum_acoustic_reliability
            ),

        )
    )

    input_result = (
        validate_accent_classification_input(
            input_validation_request
        )
    )

    if (
        input_result.status
        == "insufficient_evidence"
    ):
        logger.info(
            "Agent 5 stopped before Gemini because the "
            "input evidence was insufficient"
        )

        return _create_insufficient_evidence_result(
            request=validated_request,
            limitations=list(
                input_result.limitations
            ),
            warnings=list(
                input_result.warnings
            ),
        )

    if (
        input_result.status
        == "terminal_failure"
    ):
        if input_result.error is None:
            return _create_invalid_request_result(
                request_id=(
                    validated_request.request_id
                ),
                message=(
                    "The input-validation tool returned "
                    "terminal_failure without an error."
                ),
            )

        return _create_failure_result(
            request_id=(
                validated_request.request_id
            ),
            status="terminal_failure",
            error=input_result.error,
            attempt_count=0,
            warnings=list(
                input_result.warnings
            ),
            limitations=list(
                input_result.limitations
            ),
        )

    selected_audio_path = (
        input_result.selected_audio_path
    )

    if selected_audio_path is None:
        return _create_invalid_request_result(
            request_id=(
                validated_request.request_id
            ),
            message=(
                "Successful input validation did not "
                "return selected_audio_path."
            ),
        )

    accumulated_warnings = _normalize_messages(
        validated_request.warnings,
        input_result.warnings,
    )

    accumulated_limitations = _normalize_messages(
        validated_request.limitations,
        input_result.limitations,
    )

    correction_feedback: list[str] = []
    previous_error: AccentClassificationError | None = None

    for attempt_number in range(
        1,
        MAXIMUM_ESTIMATION_ATTEMPTS + 1,
    ):
        logger.info(
            "Agent 5 Gemini attempt %s of %s",
            attempt_number,
            MAXIMUM_ESTIMATION_ATTEMPTS,
        )

        estimation_request = (
            GeminiAccentEstimationRequest(
                request_id=(
                    validated_request.request_id
                ),
                selected_audio_path=(
                    selected_audio_path
                ),
                allowed_accent_labels=list(
                    validated_request
                    .allowed_accent_labels
                ),
                available_evidence=list(
                    validated_request
                    .available_evidence
                ),
                audio_quality_score=(
                    validated_request
                    .audio_quality_score
                ),
                acoustic_reliability=(
                    validated_request
                    .acoustic_reliability
                ),
                usable_speech_seconds=(
                    validated_request
                    .usable_speech_seconds
                ),
                linguistic_reliability=(
                    validated_request
                    .linguistic_reliability
                ),
                transcription_quality_score=(
                    validated_request
                    .transcription_quality_score
                ),
                warnings=list(
                    accumulated_warnings
                ),
                limitations=list(
                    accumulated_limitations
                ),
                attempt_number=attempt_number,
                correction_feedback=list(
                    correction_feedback
                ),
            )
        )

        estimation_result = (
            estimate_accent_with_gemini(
                estimation_request
            )
        )

        accumulated_warnings = _normalize_messages(
            accumulated_warnings,
            estimation_result.warnings,
        )

        accumulated_limitations = _normalize_messages(
            accumulated_limitations,
            estimation_result.limitations,
        )

        if estimation_result.status != "success":
            previous_error = (
                estimation_result.error
            )

            if (
                estimation_result.status
                == "retryable_failure"
                and attempt_number
                < MAXIMUM_ESTIMATION_ATTEMPTS
            ):
                correction_feedback = [
                    (
                        "Return valid structured output "
                        "using only the configured labels "
                        "and available evidence IDs."
                    )
                ]

                continue

            if (
                estimation_result.error
                is not None
                and estimation_result.status
                == "terminal_failure"
            ):
                return _create_failure_result(
                    request_id=(
                        validated_request.request_id
                    ),
                    status="terminal_failure",
                    error=(
                        estimation_result.error
                    ),
                    attempt_count=attempt_number,
                    warnings=(
                        accumulated_warnings
                    ),
                    limitations=(
                        accumulated_limitations
                    ),
                )

            return _create_retry_limit_result(
                request=validated_request,
                attempt_count=attempt_number,
                previous_error=previous_error,
                warnings=accumulated_warnings,
                limitations=(
                    accumulated_limitations
                ),
            )

        estimate = estimation_result.estimate

        if estimate is None:
            previous_error = (
                create_accent_classification_error(
                    component=COMPONENT_NAME,
                    error_code=(
                        AccentClassificationErrorCode
                        .INVALID_GEMINI_ACCENT_OUTPUT
                    ),
                    message=(
                        "Gemini returned success without "
                        "a structured accent estimate."
                    ),
                    user_message=(
                        "The generated accent estimate "
                        "was invalid."
                    ),
                    retryable=True,
                )
            )

            if (
                attempt_number
                < MAXIMUM_ESTIMATION_ATTEMPTS
            ):
                correction_feedback = [
                    (
                        "Return a complete structured "
                        "accent estimate."
                    )
                ]

                continue

            return _create_retry_limit_result(
                request=validated_request,
                attempt_count=attempt_number,
                previous_error=previous_error,
                warnings=accumulated_warnings,
                limitations=(
                    accumulated_limitations
                ),
            )

        evidence_validation_request = (
            AccentEvidenceValidationRequest(
                request_id=(
                    validated_request.request_id
                ),
                estimate=estimate,
                allowed_accent_labels=list(
                    validated_request
                    .allowed_accent_labels
                ),
                available_evidence=list(
                    validated_request
                    .available_evidence
                ),
            )
        )

        evidence_result = (
            validate_accent_estimation_evidence(
                evidence_validation_request
            )
        )

        accumulated_warnings = _normalize_messages(
            accumulated_warnings,
            evidence_result.warnings,
        )

        accumulated_limitations = _normalize_messages(
            accumulated_limitations,
            evidence_result.limitations,
        )

        if evidence_result.status != "success":
            previous_error = evidence_result.error

            if (
                evidence_result.status
                == "retryable_failure"
                and attempt_number
                < MAXIMUM_ESTIMATION_ATTEMPTS
            ):
                correction_feedback = list(
                    evidence_result
                    .correction_feedback
                )

                continue

            if (
                evidence_result.error is not None
                and evidence_result.status
                == "terminal_failure"
            ):
                return _create_failure_result(
                    request_id=(
                        validated_request.request_id
                    ),
                    status="terminal_failure",
                    error=evidence_result.error,
                    attempt_count=attempt_number,
                    warnings=(
                        accumulated_warnings
                    ),
                    limitations=(
                        accumulated_limitations
                    ),
                )

            return _create_retry_limit_result(
                request=validated_request,
                attempt_count=attempt_number,
                previous_error=previous_error,
                warnings=accumulated_warnings,
                limitations=(
                    accumulated_limitations
                ),
            )

        decision_request = AccentDecisionRequest(
            request_id=(
                validated_request.request_id
            ),
            hypotheses=list(
                evidence_result
                .validated_hypotheses
            ),
            evidence_agreement=(
                estimate.evidence_agreement
            ),
            acoustic_reliability=(
                validated_request
                .acoustic_reliability
            ),
            linguistic_reliability=(
                validated_request
                .linguistic_reliability
            ),
            audio_quality_score=(
                validated_request
                .audio_quality_score
            ),
            usable_speech_seconds=(
                validated_request
                .usable_speech_seconds
            ),
            explanation=(
                estimate.explanation
            ),
            limitations=_normalize_messages(
                accumulated_limitations,
                estimate.limitations,
            ),
            minimum_usable_speech_seconds=(
                settings
                .accent_minimum_usable_speech_seconds
            ),
            minimum_audio_quality_score=(
                settings
                .accent_minimum_audio_quality_score
            ),
            minimum_acoustic_reliability=(
                settings
                .accent_minimum_acoustic_reliability
            ),
            minimum_top_support_score=(
                settings
                .accent_minimum_top_support_score
            ),
            minimum_top_two_margin=(
                settings
                .accent_minimum_top_two_margin
            ),
        )

        decision_result = make_accent_decision(
            decision_request
        )

        if (
            decision_result.status
            == "terminal_failure"
        ):
            if decision_result.error is None:
                return _create_invalid_request_result(
                    request_id=(
                        validated_request.request_id
                    ),
                    message=(
                        "The decision tool returned "
                        "terminal_failure without an error."
                    ),
                )

            return _create_failure_result(
                request_id=(
                    validated_request.request_id
                ),
                status="terminal_failure",
                error=decision_result.error,
                attempt_count=attempt_number,
                warnings=accumulated_warnings,
                limitations=(
                    accumulated_limitations
                ),
            )

        final_limitations = _normalize_messages(
            accumulated_limitations,
            decision_result.limitations,
        )

        if (
            decision_result.status
            in {
                "ambiguous",
                "insufficient_evidence",
            }
            and not final_limitations
        ):
            final_limitations = [
                (
                    "The available evidence did not "
                    "support a stable accent decision."
                )
            ]

        final_result = AccentClassificationResult(
            status=decision_result.status,
            request_id=(
                validated_request.request_id
            ),
            predicted_accent=(
                decision_result
                .predicted_accent
            ),
            confidence_band=(
                decision_result
                .confidence_band
            ),
            hypotheses=list(
                decision_result
                .ranked_hypotheses
            ),
            top_support_score=(
                decision_result
                .top_support_score
            ),
            second_support_score=(
                decision_result
                .second_support_score
            ),
            top_two_margin=(
                decision_result
                .top_two_margin
            ),
            supporting_evidence_ids=list(
                decision_result
                .supporting_evidence_ids
            ),
            conflicting_evidence_ids=list(
                decision_result
                .conflicting_evidence_ids
            ),
            acoustic_reliability=(
                validated_request
                .acoustic_reliability
            ),
            linguistic_reliability=(
                validated_request
                .linguistic_reliability
            ),
            evidence_agreement=(
                decision_result
                .evidence_agreement
            ),
            explanation=estimate.explanation,
            requires_review=(
                decision_result
                .requires_review
            ),
            attempt_count=attempt_number,
            warnings=accumulated_warnings,
            limitations=final_limitations,
            error=None,
        )

        logger.info(
            "Accent Classification Agent completed: "
            "request_id=%s, status=%s, accent=%s, "
            "attempts=%s, margin=%.3f",
            validated_request.request_id,
            final_result.status,
            final_result.predicted_accent,
            final_result.attempt_count,
            final_result.top_two_margin,
        )

        return final_result

    return _create_retry_limit_result(
        request=validated_request,
        attempt_count=(
            MAXIMUM_ESTIMATION_ATTEMPTS
        ),
        previous_error=previous_error,
        warnings=accumulated_warnings,
        limitations=accumulated_limitations,
    )