from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from models.accent_classification_models import (
    AccentEvidenceReference,
    GeminiAccentEstimate,
    GeminiAccentEstimationRequest,
)
from tools.classification.gemini_accent_estimation_tool import (
    _build_prompt,
    _classify_api_exception,
    _extract_estimate,
    _format_evidence_inventory,
    _get_remote_file_state,
    estimate_accent_with_gemini,
)


REQUEST_ID = "gemini_accent_test"

MODEL_NAME = "gemini-2.5-flash"


def _write_audio_file(
    tmp_path: Path,
) -> Path:
    """
    Create a non-empty placeholder WAV.

    Audio decoding belongs to the input-validation tool. The
    Gemini estimation tool only checks that the file exists.
    """

    audio_path = (
        tmp_path
        / "selected_speech.wav"
    )

    audio_path.write_bytes(
        b"RIFF_test_wav_content"
    )

    return audio_path


def _create_acoustic_evidence(
) -> AccentEvidenceReference:
    """Create valid acoustic evidence."""

    return AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="pronunciation",
        summary=(
            "Validated pronunciation and prosodic "
            "evidence."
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
        reliability=0.60,
        segment_ids=[
            "transcript_segment_1",
        ],
        limitations=[],
    )


def _create_request(
    audio_path: Path,
    **overrides: object,
) -> GeminiAccentEstimationRequest:
    """Create a valid Gemini estimation request."""

    request_data: dict[str, object] = {
        "request_id": REQUEST_ID,
        "selected_audio_path": (
            audio_path
        ),
        "allowed_accent_labels": [
            "american_english",
            "british_english",
            "indian_english",
            "australian_english",
            "other",
            "uncertain",
        ],
        "available_evidence": [
            _create_acoustic_evidence(),
            _create_linguistic_evidence(),
        ],
        "audio_quality_score": 0.90,
        "acoustic_reliability": 0.85,
        "usable_speech_seconds": 30.0,
        "linguistic_reliability": 0.65,
        "transcription_quality_score": 0.90,
        "warnings": [],
        "limitations": [],
        "attempt_number": 1,
        "correction_feedback": [],
    }

    request_data.update(
        overrides
    )

    return (
        GeminiAccentEstimationRequest
        .model_validate(
            request_data
        )
    )


def _create_estimate(
) -> GeminiAccentEstimate:
    """Create a valid structured Gemini estimate."""

    return GeminiAccentEstimate(
        hypotheses=[
            {
                "accent": "indian_english",
                "support_score": 0.82,
                "supporting_evidence_ids": [
                    "acoustic_evidence_1",
                ],
                "conflicting_evidence_ids": [],
                "observations": [
                    (
                        "The pronunciation and rhythm "
                        "support this speech category."
                    )
                ],
            },
            {
                "accent": "british_english",
                "support_score": 0.55,
                "supporting_evidence_ids": [
                    "linguistic_evidence_1",
                ],
                "conflicting_evidence_ids": [],
                "observations": [
                    (
                        "Some secondary linguistic "
                        "evidence supports this category."
                    )
                ],
            },
        ],
        evidence_agreement="agreeing",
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
            "The first speech-pattern hypothesis receives "
            "the strongest validated support."
        ),
        limitations=[
            (
                "Accent labels describe speech patterns "
                "and not speaker identity."
            )
        ],
    )


def _create_remote_file(
) -> SimpleNamespace:
    """Create a mocked uploaded Gemini file."""

    return SimpleNamespace(
        name="files/agent5-test-audio",
        uri="https://example.test/audio",
        mime_type="audio/wav",
        state=SimpleNamespace(
            name="ACTIVE"
        ),
    )


def _create_client(
    *,
    estimate: GeminiAccentEstimate | None = None,
) -> MagicMock:
    """Create a mocked Google Gen AI client."""

    client = MagicMock()

    remote_file = _create_remote_file()

    client.files.upload.return_value = (
        remote_file
    )

    client.models.generate_content.return_value = (
        SimpleNamespace(
            parsed=(
                estimate
                if estimate is not None
                else _create_estimate()
            ),
            text=None,
        )
    )

    return client


# ================================================================
# Prompt and evidence formatting
# ================================================================


def test_format_evidence_inventory_contains_required_fields(
) -> None:
    """Evidence prompt data should remain traceable."""

    formatted = _format_evidence_inventory(
        [
            _create_acoustic_evidence(),
        ]
    )

    assert (
        '"evidence_id": '
        '"acoustic_evidence_1"'
        in formatted
    )

    assert (
        '"source": "acoustic"'
        in formatted
    )

    assert (
        '"segment_ids"'
        in formatted
    )

    assert (
        '"reliability": 0.9'
        in formatted
    )


def test_build_prompt_contains_constraints(
    tmp_path: Path,
) -> None:
    """The prompt should constrain labels and identity claims."""

    request = _create_request(
        _write_audio_file(
            tmp_path
        )
    )

    prompt = _build_prompt(
        request
    )

    assert "indian_english" in prompt
    assert "uncertain" in prompt

    assert (
        "not a calibrated probability"
        in prompt
    )

    assert (
        "not inferring nationality"
        in prompt
    )

    assert (
        "Do not calculate a final confidence band"
        in prompt
    )


def test_build_prompt_includes_retry_feedback(
    tmp_path: Path,
) -> None:
    """The second attempt should include correction feedback."""

    request = _create_request(
        _write_audio_file(
            tmp_path
        ),
        attempt_number=2,
        correction_feedback=[
            (
                "Use only available evidence IDs."
            )
        ],
    )

    prompt = _build_prompt(
        request
    )

    assert "correction attempt 2" in prompt

    assert (
        "Use only available evidence IDs."
        in prompt
    )


# ================================================================
# Response extraction
# ================================================================


def test_extract_estimate_accepts_parsed_model(
) -> None:
    """A Pydantic parsed response should be returned directly."""

    estimate = _create_estimate()

    response = SimpleNamespace(
        parsed=estimate,
        text=None,
    )

    extracted = _extract_estimate(
        response
    )

    assert extracted == estimate


def test_extract_estimate_accepts_parsed_dictionary(
) -> None:
    """A parsed dictionary should be validated."""

    estimate = _create_estimate()

    response = SimpleNamespace(
        parsed=estimate.model_dump(
            mode="json"
        ),
        text=None,
    )

    extracted = _extract_estimate(
        response
    )

    assert (
        extracted.hypotheses[0].accent
        == "indian_english"
    )


def test_extract_estimate_accepts_json_text(
) -> None:
    """Valid JSON text should be parsed when parsed is absent."""

    estimate = _create_estimate()

    response = SimpleNamespace(
        parsed=None,
        text=estimate.model_dump_json(),
    )

    extracted = _extract_estimate(
        response
    )

    assert extracted == estimate


def test_extract_estimate_rejects_empty_response(
) -> None:
    """An empty response should be rejected."""

    response = SimpleNamespace(
        parsed=None,
        text="",
    )

    with pytest.raises(
        ValueError,
        match="no structured response text",
    ):
        _extract_estimate(
            response
        )


# ================================================================
# Remote-file state
# ================================================================


@pytest.mark.parametrize(
    (
        "state",
        "expected",
    ),
    [
        (
            SimpleNamespace(
                name="ACTIVE"
            ),
            "ACTIVE",
        ),
        (
            "PROCESSING",
            "PROCESSING",
        ),
        (
            None,
            "UNKNOWN",
        ),
    ],
)
def test_get_remote_file_state(
    state: object,
    expected: str,
) -> None:
    """Remote-file states should be normalized."""

    remote_file = SimpleNamespace(
        state=state
    )

    assert (
        _get_remote_file_state(
            remote_file
        )
        == expected
    )


# ================================================================
# Exception classification
# ================================================================


@pytest.mark.parametrize(
    (
        "exception",
        "expected_code",
        "expected_retryable",
    ),
    [
        (
            RuntimeError(
                "401 unauthenticated API key"
            ),
            "AUTHENTICATION_FAILED",
            False,
        ),
        (
            RuntimeError(
                "403 permission denied"
            ),
            "PERMISSION_DENIED",
            False,
        ),
        (
            RuntimeError(
                "429 resource exhausted"
            ),
            "ACCENT_ESTIMATION_RATE_LIMITED",
            True,
        ),
        (
            TimeoutError(
                "request timed out"
            ),
            "ACCENT_ESTIMATION_TIMEOUT",
            True,
        ),
        (
            RuntimeError(
                "model unavailable 404"
            ),
            "ACCENT_MODEL_UNAVAILABLE",
            False,
        ),
        (
            RuntimeError(
                "temporary service failure"
            ),
            "ACCENT_ESTIMATION_API_FAILED",
            True,
        ),
    ],
)
def test_classify_api_exception(
    exception: Exception,
    expected_code: str,
    expected_retryable: bool,
) -> None:
    """SDK failures should map to controlled errors."""

    error_code, retryable = (
        _classify_api_exception(
            exception
        )
    )

    assert error_code == expected_code
    assert retryable is expected_retryable


# ================================================================
# Main tool
# ================================================================


def test_successful_estimation_returns_structured_result(
    tmp_path: Path,
) -> None:
    """A valid mocked Gemini response should succeed."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "success"
    assert result.error is None
    assert result.estimate is not None

    assert result.model_name == MODEL_NAME
    assert result.attempt_number == 1

    assert (
        result.estimate
        .hypotheses[0]
        .accent
        == "indian_english"
    )

    client.files.upload.assert_called_once()

    client.models.generate_content.assert_called_once()

    client.files.delete.assert_called_once_with(
        name="files/agent5-test-audio"
    )


def test_missing_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A nonexistent selected WAV should fail before Gemini."""

    missing_path = (
        tmp_path
        / "missing_selected_speech.wav"
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                missing_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_NOT_FOUND"
    )


def test_directory_audio_path_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """The selected-audio path must reference a file."""

    directory_path = (
        tmp_path
        / "selected_speech.wav"
    )

    directory_path.mkdir()

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                directory_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_PATH_INVALID"
    )


def test_missing_api_key_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 5 should fail safely when the key is absent."""

    audio_path = _write_audio_file(
        tmp_path
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value=None,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "GEMINI_API_KEY_MISSING"
    )


def test_upload_failure_returns_retryable_failure(
    tmp_path: Path,
) -> None:
    """A temporary upload failure should be retryable."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    client.files.upload.side_effect = (
        RuntimeError(
            "temporary upload service failure"
        )
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "retryable_failure"
    assert result.error is not None
    assert result.error.retryable is True

    assert (
        result.error.error_code
        == "ACCENT_ESTIMATION_API_FAILED"
    )


def test_rate_limit_returns_retryable_failure(
    tmp_path: Path,
) -> None:
    """A Gemini rate limit should be retryable."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    client.models.generate_content.side_effect = (
        RuntimeError(
            "429 resource exhausted"
        )
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "ACCENT_ESTIMATION_RATE_LIMITED"
    )

    client.files.delete.assert_called_once()


def test_timeout_returns_retryable_failure(
    tmp_path: Path,
) -> None:
    """Upload processing timeout should be retryable."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_wait_for_remote_file"
            ),
            side_effect=TimeoutError(
                "Remote audio processing timed out."
            ),
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "retryable_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "ACCENT_ESTIMATION_TIMEOUT"
    )

    client.files.delete.assert_called_once()


def test_invalid_structured_response_returns_retryable_failure(
    tmp_path: Path,
) -> None:
    """Invalid Gemini JSON should request one correction retry."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    client.models.generate_content.return_value = (
        SimpleNamespace(
            parsed=None,
            text='{"invalid": "response"}',
        )
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "retryable_failure"
    assert result.error is not None
    assert result.error.retryable is True

    assert (
        result.error.error_code
        == "ACCENT_ESTIMATION_PARSING_FAILED"
    )

    client.files.delete.assert_called_once()


def test_authentication_failure_is_terminal(
    tmp_path: Path,
) -> None:
    """Authentication errors should not be retried."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    client.models.generate_content.side_effect = (
        RuntimeError(
            "401 unauthenticated API key"
        )
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "terminal_failure"
    assert result.error is not None
    assert result.error.retryable is False

    assert (
        result.error.error_code
        == "AUTHENTICATION_FAILED"
    )


def test_cleanup_failure_does_not_discard_success(
    tmp_path: Path,
) -> None:
    """Remote-file cleanup failure should not invalidate output."""

    audio_path = _write_audio_file(
        tmp_path
    )

    client = _create_client()

    client.files.delete.side_effect = (
        RuntimeError(
            "cleanup failed"
        )
    )

    with (
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_api_key"
            ),
            return_value="test-api-key",
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "_resolve_model_name"
            ),
            return_value=MODEL_NAME,
        ),
        patch(
            (
                "tools.classification."
                "gemini_accent_estimation_tool."
                "genai.Client"
            ),
            return_value=client,
        ),
    ):
        result = estimate_accent_with_gemini(
            _create_request(
                audio_path
            )
        )

    assert result.status == "success"
    assert result.estimate is not None
    assert result.error is None

    client.files.delete.assert_called_once()