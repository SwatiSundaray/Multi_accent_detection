import json
import os
from pathlib import Path

import pytest

from agents.accent_classification_agent import (
    run_accent_classification_agent,
)
from models.accent_classification_models import (
    AccentClassificationRequest,
    AccentEvidenceReference,
)
from config.settings import get_settings

pytestmark = pytest.mark.integration


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)


DEFAULT_AUDIO_PATH = (
    PROJECT_ROOT
    / "storage"
    / "temp"
    /"agent4_integration_d5692b2fd931448f8559149daafb5769"
    /"agent4"
    / "selected_speech.wav"
)


def _get_audio_path() -> Path:
    """
    Return the real WAV path used by the integration test.

    The AGENT5_TEST_AUDIO_PATH environment variable can override
    the default path.
    """

    configured_path = os.getenv(
        "AGENT5_TEST_AUDIO_PATH"
    )

    if configured_path:
        return Path(
            configured_path
        ).expanduser().resolve()

    return DEFAULT_AUDIO_PATH.resolve()


def _create_evidence() -> list[
    AccentEvidenceReference
]:
    """
    Create a minimal real Agent 5 evidence inventory.

    The audio remains the primary evidence. These records represent
    the validated Agent 4 and Agent 3 inputs normally produced by
    the graph.
    """

    return [
        AccentEvidenceReference(
            evidence_id="acoustic_evidence_1",
            source="acoustic",
            evidence_type=(
                "selected_speech_audio"
            ),
            summary=(
                "Agent 4 selected this speech as usable "
                "single-speaker audio for accent analysis."
            ),
            reliability=0.85,
            segment_ids=[
                "acoustic_segment_1",
            ],
            limitations=[],
        ),
        AccentEvidenceReference(
            evidence_id="linguistic_evidence_1",
            source="linguistic",
            evidence_type=(
                "transcription_context"
            ),
            summary=(
                "The transcript contains usable English "
                "speech, but linguistic evidence is "
                "secondary to the supplied audio."
            ),
            reliability=0.50,
            segment_ids=[
                "transcript_segment_1",
            ],
            limitations=[
                (
                    "The linguistic evidence does not "
                    "independently determine accent."
                )
            ],
        ),
    ]


def test_agent5_live_gemini_classification(
) -> None:
    """
    Run Agent 5 against Gemini using a real WAV file.

    This test:
    - reads a real selected_speech.wav,
    - uploads it to Gemini,
    - validates Gemini's evidence references,
    - applies the deterministic decision tool,
    - prints and saves the real Agent 5 result.

    This test consumes Gemini API quota.
    """

    audio_path = _get_audio_path()

    assert audio_path.exists(), (
        "Real test audio does not exist: "
        f"{audio_path}\n"
        "Place selected_speech.wav at the default path or "
        "set AGENT5_TEST_AUDIO_PATH."
    )

    assert audio_path.is_file(), (
        "The Agent 5 test-audio path is not a file: "
        f"{audio_path}"
    )

    assert (
        audio_path.suffix.lower()
        == ".wav"
    ), (
        "Agent 5 integration testing requires a WAV file."
    )
    settings = get_settings()

    assert settings.gemini_api_key is not None, (
        "GEMINI_API_KEY is missing from the project .env file."
    )

    assert (
        settings.get_gemini_api_key()
    ), (
        "GEMINI_API_KEY is empty in the project .env file."
    )
    

    request = AccentClassificationRequest(
        request_id=(
            "agent5_live_integration_test"
        ),
        parallel_join_complete=True,
        joined_evidence_ready=True,
        acoustic_analysis_status="success",
        linguistic_analysis_status="limited",
        selected_audio_path=audio_path,
        selected_segment_ids=[
            "acoustic_segment_1",
        ],
        usable_speech_seconds=30.0,
        audio_quality_score=0.90,
        acoustic_reliability=0.85,
        speaker_status="single_speaker",
        transcription_quality_score=0.80,
        linguistic_reliability=0.50,
        available_evidence=(
            _create_evidence()
        ),
        warnings=[],
        limitations=[
            (
                "This integration test uses manually "
                "provided quality and reliability metadata."
            )
        ],
        allowed_accent_labels=[
            "american_english",
            "british_english",
            "indian_english",
            "australian_english",
            "other",
            "uncertain",
        ],
    )

    result = run_accent_classification_agent(
        request
    )

    result_data = result.model_dump(
        mode="json"
    )

    output_path = (
        PROJECT_ROOT
        / "agent5_live_result.json"
    )

    output_path.write_text(
        json.dumps(
            result_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n\nAgent 5 live result:\n"
    )

    print(
        json.dumps(
            result_data,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nSaved result to: "
        f"{output_path}\n"
    )

    assert result.status in {
        "success",
        "ambiguous",
        "insufficient_evidence",
    }, (
        "Agent 5 returned a technical failure: "
        f"{result_data}"
    )

    assert result.error is None

    if result.status == "success":
        assert (
            result.predicted_accent
            is not None
        )

        assert result.hypotheses

        assert (
            result.predicted_accent
            == result.hypotheses[0].accent
        )

        assert (
            result.top_support_score
            >= 0.60
        )

        assert (
            result.top_two_margin
            >= 0.15
        )

        assert (
            result.requires_review
            is False
        )

    elif result.status == "ambiguous":
        assert (
            result.predicted_accent
            is None
        )

        assert result.hypotheses

        assert (
            result.requires_review
            is True
        )

        assert result.limitations

    else:
        assert (
            result.predicted_accent
            is None
        )

        assert (
            result.confidence_band
            == "low"
        )

        assert result.limitations