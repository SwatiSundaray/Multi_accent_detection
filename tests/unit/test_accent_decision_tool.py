from copy import deepcopy

import pytest

from models.accent_classification_models import (
    AccentDecisionRequest,
    AccentHypothesis,
)
from tools.classification.accent_decision_tool import (
    make_accent_decision,
)


REQUEST_ID = "accent_decision_test"


def _create_hypothesis(
    *,
    accent: str,
    support_score: float,
    supporting_evidence_ids: list[str] | None = None,
    conflicting_evidence_ids: list[str] | None = None,
) -> AccentHypothesis:
    """Create one valid accent hypothesis."""

    return AccentHypothesis(
        accent=accent,
        support_score=support_score,
        supporting_evidence_ids=(
            supporting_evidence_ids
            or []
        ),
        conflicting_evidence_ids=(
            conflicting_evidence_ids
            or []
        ),
        observations=[
            (
                "The validated evidence supports this "
                "speech-pattern hypothesis."
            )
        ],
    )


def _create_clear_hypotheses(
) -> list[AccentHypothesis]:
    """Create hypotheses supporting a clear decision."""

    return [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.82,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
                "linguistic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.55,
            supporting_evidence_ids=[
                "linguistic_evidence_2",
            ],
        ),
    ]


def _create_request(
    *,
    hypotheses: list[
        AccentHypothesis
    ] | None = None,
    **overrides: object,
) -> AccentDecisionRequest:
    """Create a valid deterministic decision request."""

    request_data: dict[str, object] = {
        "request_id": REQUEST_ID,
        "hypotheses": (
            hypotheses
            if hypotheses is not None
            else _create_clear_hypotheses()
        ),
        "evidence_agreement": "agreeing",
        "acoustic_reliability": 0.90,
        "linguistic_reliability": 0.70,
        "audio_quality_score": 0.90,
        "usable_speech_seconds": 30.0,
        "explanation": (
            "The first hypothesis has the strongest "
            "validated support."
        ),
        "limitations": [],
        "minimum_usable_speech_seconds": 10.0,
        "minimum_audio_quality_score": 0.50,
        "minimum_acoustic_reliability": 0.50,
        "minimum_top_support_score": 0.60,
        "minimum_top_two_margin": 0.15,
    }

    request_data.update(
        overrides
    )

    return AccentDecisionRequest.model_validate(
        request_data
    )


def test_clear_hypothesis_returns_success(
) -> None:
    """A clear top hypothesis should produce success."""

    result = make_accent_decision(
        _create_request()
    )

    assert result.status == "success"

    assert (
        result.predicted_accent
        == "indian_english"
    )

    assert result.confidence_band == "high"
    assert result.requires_review is False
    assert result.error is None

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


def test_hypotheses_are_sorted_before_decision(
) -> None:
    """Input ordering must not determine the prediction."""

    hypotheses = [
        _create_hypothesis(
            accent="british_english",
            support_score=0.55,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="indian_english",
            support_score=0.82,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses
        )
    )

    assert result.status == "success"

    assert [
        hypothesis.accent
        for hypothesis
        in result.ranked_hypotheses
    ] == [
        "indian_english",
        "british_english",
    ]

    assert (
        result.predicted_accent
        == "indian_english"
    )


def test_top_two_margin_is_calculated_deterministically(
) -> None:
    """The decision tool should calculate the score margin."""

    hypotheses = [
        _create_hypothesis(
            accent="american_english",
            support_score=0.7534567,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.5012341,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses
        )
    )

    assert result.top_two_margin == pytest.approx(
        0.252223
    )


def test_single_hypothesis_uses_zero_second_score(
) -> None:
    """A single hypothesis should use zero as second score."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.80,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        )
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            evidence_agreement="acoustic_only",
        )
    )

    assert result.status == "success"

    assert result.second_support_score == 0.0

    assert result.top_two_margin == pytest.approx(
        0.80
    )


@pytest.mark.parametrize(
    (
        "field_name",
        "field_value",
        "expected_fragment",
    ),
    [
        (
            "usable_speech_seconds",
            9.0,
            "usable speech",
        ),
        (
            "audio_quality_score",
            0.40,
            "audio quality",
        ),
        (
            "acoustic_reliability",
            0.40,
            "acoustic reliability",
        ),
    ],
)
def test_weak_input_evidence_returns_insufficient_evidence(
    field_name: str,
    field_value: float,
    expected_fragment: str,
) -> None:
    """Evidence below a minimum threshold should be insufficient."""

    request = _create_request(
        limitations=[
            (
                f"The {expected_fragment} is below the "
                "configured minimum."
            )
        ],
        **{
            field_name: field_value,
        },
    )

    result = make_accent_decision(
        request
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.predicted_accent is None
    assert result.confidence_band == "low"
    assert result.requires_review is False
    assert result.error is None
    assert result.limitations


def test_threshold_boundary_is_accepted(
) -> None:
    """Values equal to minimum thresholds should be usable."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.75,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.60,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            usable_speech_seconds=10.0,
            audio_quality_score=0.50,
            acoustic_reliability=0.50,
        )
    )

    assert result.status == "success"

    assert result.top_two_margin == pytest.approx(
        0.15
    )


def test_low_top_support_score_returns_ambiguous(
) -> None:
    """A weak top hypothesis should not force a prediction."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.58,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.35,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            limitations=[
                (
                    "The highest support score is below "
                    "the configured minimum."
                )
            ],
        )
    )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None
    assert result.confidence_band == "medium"
    assert result.requires_review is True
    assert result.error is None


def test_small_top_two_margin_returns_ambiguous(
) -> None:
    """Closely ranked hypotheses should be ambiguous."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.74,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.68,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            limitations=[
                (
                    "The two strongest hypotheses are "
                    "too close."
                )
            ],
        )
    )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None
    assert result.requires_review is True

    assert result.top_two_margin == pytest.approx(
        0.06
    )


def test_conflicting_modalities_return_ambiguous(
) -> None:
    """Conflicting evidence must not produce success."""

    result = make_accent_decision(
        _create_request(
            evidence_agreement="conflicting",
            limitations=[
                (
                    "Acoustic and linguistic evidence "
                    "conflict."
                )
            ],
        )
    )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None
    assert result.requires_review is True


@pytest.mark.parametrize(
    "accent",
    [
        "other",
        "uncertain",
    ],
)
def test_abstention_label_returns_ambiguous(
    accent: str,
) -> None:
    """Other or uncertain must not become a successful label."""

    hypotheses = [
        _create_hypothesis(
            accent=accent,
            support_score=0.80,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
        ),
        _create_hypothesis(
            accent="indian_english",
            support_score=0.40,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            evidence_agreement="acoustic_only",
            limitations=[
                (
                    "The evidence does not support a "
                    "stable configured accent category."
                )
            ],
        )
    )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None
    assert result.requires_review is True


def test_supporting_evidence_ids_are_deduplicated(
) -> None:
    """Combined supporting evidence should be unique."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.82,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
                "shared_evidence",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.55,
            supporting_evidence_ids=[
                "shared_evidence",
                "linguistic_evidence_1",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
        )
    )

    assert result.supporting_evidence_ids == [
        "acoustic_evidence_1",
        "shared_evidence",
        "linguistic_evidence_1",
    ]


def test_conflicting_evidence_ids_are_deduplicated(
) -> None:
    """Combined conflicting evidence should be unique."""

    hypotheses = [
        _create_hypothesis(
            accent="indian_english",
            support_score=0.82,
            supporting_evidence_ids=[
                "acoustic_evidence_1",
            ],
            conflicting_evidence_ids=[
                "conflict_1",
            ],
        ),
        _create_hypothesis(
            accent="british_english",
            support_score=0.55,
            supporting_evidence_ids=[
                "linguistic_evidence_1",
            ],
            conflicting_evidence_ids=[
                "conflict_1",
                "conflict_2",
            ],
        ),
    ]

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses
        )
    )

    assert result.conflicting_evidence_ids == [
        "conflict_1",
        "conflict_2",
    ]


def test_custom_thresholds_are_applied(
) -> None:
    """Decision behavior should use thresholds from the request."""

    hypotheses = [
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

    result = make_accent_decision(
        _create_request(
            hypotheses=hypotheses,
            minimum_top_support_score=0.90,
            limitations=[
                (
                    "The highest support score is below "
                    "the stricter configured threshold."
                )
            ],
        )
    )

    assert result.status == "ambiguous"
    assert result.predicted_accent is None


def test_decision_does_not_mutate_request(
) -> None:
    """The decision tool should treat its request as read-only."""

    request = _create_request()

    original_request = deepcopy(
        request
    )

    make_accent_decision(
        request
    )

    assert request == original_request