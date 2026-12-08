import logging

from pydantic import ValidationError

from models.accent_classification_models import (
    AccentDecisionRequest,
    AccentDecisionResult,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


logger = logging.getLogger(__name__)

COMPONENT_NAME = (
    "accent_decision_tool"
)


def make_accent_decision(
    request: AccentDecisionRequest,
) -> AccentDecisionResult:
    """
    Deterministically convert validated hypotheses into the
    final Agent 5 decision.

    This tool NEVER calls Gemini.
    """

    try:
        request = (
            AccentDecisionRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        error = (
            create_accent_classification_error(
                component=COMPONENT_NAME,
                error_code=(
                    AccentClassificationErrorCode
                    .INVALID_REQUEST
                ),
                message=str(exc),
                user_message=(
                    "The accent decision request is invalid."
                ),
            )
        )

        return AccentDecisionResult(
            status="terminal_failure",
            confidence_band="low",
            evidence_agreement="acoustic_only",
            error=error,
        )

    ranked_hypotheses = sorted(
        request.hypotheses,
        key=lambda item: item.support_score,
        reverse=True,
    )

    top_score = (
        ranked_hypotheses[0].support_score
    )

    second_score = (
        ranked_hypotheses[1].support_score
        if len(ranked_hypotheses) > 1
        else 0.0
    )

    top_two_margin = round(
        top_score - second_score,
        6,
    )

    top_hypothesis = (
        ranked_hypotheses[0]
    )

    supporting_evidence_ids = list(
        top_hypothesis.supporting_evidence_ids
    )

    conflicting_evidence_ids = list(
         top_hypothesis.conflicting_evidence_ids
    )

    # ---------------------------------------------------------
    # Insufficient evidence
    # ---------------------------------------------------------

    if (
        request.usable_speech_seconds
        < request.minimum_usable_speech_seconds
        or request.audio_quality_score
        < request.minimum_audio_quality_score
        or request.acoustic_reliability
        < request.minimum_acoustic_reliability
    ):
        return AccentDecisionResult(
            status="insufficient_evidence",
            predicted_accent=None,
            ranked_hypotheses=ranked_hypotheses,
            top_support_score=top_score,
            second_support_score=second_score,
            top_two_margin=top_two_margin,
            confidence_band="low",
            evidence_agreement=(
                request.evidence_agreement
            ),
            supporting_evidence_ids=(
                supporting_evidence_ids
            ),
            conflicting_evidence_ids=(
                conflicting_evidence_ids
            ),
            requires_review=False,
            decision_reasons=[
                (
                    "Evidence quality is below the "
                    "minimum threshold."
                )
            ],
            limitations=list(
                request.limitations
            ),
            error=None,
        )

    # ---------------------------------------------------------
    # Ambiguous
    # ---------------------------------------------------------

    if (
        top_score
        < request.minimum_top_support_score
        or top_two_margin
        < request.minimum_top_two_margin
        or request.evidence_agreement
        == "conflicting"
        or top_hypothesis.accent
        in {
            "other",
            "uncertain",
        }
    ):
        return AccentDecisionResult(
            status="ambiguous",
            predicted_accent=None,
            ranked_hypotheses=ranked_hypotheses,
            top_support_score=top_score,
            second_support_score=second_score,
            top_two_margin=top_two_margin,
            confidence_band="medium",
            evidence_agreement=(
                request.evidence_agreement
            ),
            supporting_evidence_ids=(
                supporting_evidence_ids
            ),
            conflicting_evidence_ids=(
                conflicting_evidence_ids
            ),
            requires_review=True,
            decision_reasons=[
                (
                    "The evidence does not support a "
                    "stable accent classification."
                )
            ],
            limitations=list(
                request.limitations
            ),
            error=None,
        )

    # ---------------------------------------------------------
    # Success
    # ---------------------------------------------------------

    return AccentDecisionResult(
        status="success",
        predicted_accent=(
            top_hypothesis.accent
        ),
        ranked_hypotheses=ranked_hypotheses,
        top_support_score=top_score,
        second_support_score=second_score,
        top_two_margin=top_two_margin,
        confidence_band="high",
        evidence_agreement=(
            request.evidence_agreement
        ),
        supporting_evidence_ids=(
            supporting_evidence_ids
        ),
        conflicting_evidence_ids=(
            conflicting_evidence_ids
        ),
        requires_review=False,
        decision_reasons=[
            (
                "The highest-ranked hypothesis exceeds "
                "all decision thresholds."
            )
        ],
        limitations=list(
            request.limitations
        ),
        error=None,
    )