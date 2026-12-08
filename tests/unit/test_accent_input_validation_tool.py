from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from models.accent_classification_models import (
    AccentEvidenceReference,
    AccentInputValidationRequest,
)
from tools.classification.accent_input_validation_tool import (
    validate_accent_classification_input,
)


REQUEST_ID = "accent_input_validation_test"
SAMPLE_RATE_HZ = 16_000


def _write_wav(
    output_path: Path,
    *,
    duration_seconds: float = 12.0,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    channels: int = 1,
) -> Path:
    """Create a valid synthetic WAV file."""

    sample_count = int(
        duration_seconds
        * sample_rate_hz
    )

    time_values = (
        np.arange(
            sample_count,
            dtype=np.float32,
        )
        / float(sample_rate_hz)
    )

    audio = (
        0.1
        * np.sin(
            2.0
            * np.pi
            * 220.0
            * time_values
        )
    ).astype(
        np.float32
    )

    if channels == 2:
        audio = np.column_stack(
            (
                audio,
                audio,
            )
        )

    sf.write(
        str(output_path),
        audio,
        sample_rate_hz,
        subtype="PCM_16",
    )

    return output_path


def _create_acoustic_evidence(
) -> AccentEvidenceReference:
    """Create valid acoustic evidence."""

    return AccentEvidenceReference(
        evidence_id="acoustic_evidence_1",
        source="acoustic",
        evidence_type="audio_observation",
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
    audio_path: Path | None,
    **overrides: object,
) -> AccentInputValidationRequest:
    """Create a valid input-validation request."""

    request_data: dict[str, object] = {
        "request_id": REQUEST_ID,
        "parallel_join_complete": True,
        "joined_evidence_ready": True,
        "acoustic_analysis_status": "success",
        "linguistic_analysis_status": "success",
        "selected_audio_path": audio_path,
        "selected_segment_ids": [
            "acoustic_segment_1",
        ],
        "usable_speech_seconds": 12.0,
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
        "minimum_usable_speech_seconds": 10.0,
        "minimum_audio_quality_score": 0.50,
        "minimum_acoustic_reliability": 0.50,
    }

    request_data.update(
        overrides
    )

    return AccentInputValidationRequest.model_validate(
        request_data
    )


def test_valid_input_returns_success(
    tmp_path: Path,
) -> None:
    """Valid joined evidence and WAV should pass validation."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert (
        result.selected_audio_path
        == audio_path
    )

    assert (
        result.selected_audio_duration_seconds
        == pytest.approx(
            12.0,
            abs=0.01,
        )
    )

    assert (
        result.selected_audio_sample_rate_hz
        == SAMPLE_RATE_HZ
    )

    assert result.selected_audio_channels == 1

    assert result.validated_evidence_ids == [
        "acoustic_evidence_1",
        "linguistic_evidence_1",
    ]

    assert result.acoustic_evidence_ids == [
        "acoustic_evidence_1",
    ]

    assert result.linguistic_evidence_ids == [
        "linguistic_evidence_1",
    ]

    assert (
        result.linguistic_evidence_available
        is True
    )


def test_join_not_complete_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 5 must not run before branch synchronization."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            parallel_join_complete=False,
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "JOIN_NOT_COMPLETE"
    )


def test_joined_evidence_not_ready_returns_insufficient(
    tmp_path: Path,
) -> None:
    """A completed join may still lack usable evidence."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            joined_evidence_ready=False,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None
    assert result.limitations


@pytest.mark.parametrize(
    "acoustic_status",
    [
        "insufficient_evidence",
        "review_required",
        "terminal_failure",
    ],
)
def test_unusable_acoustic_status_returns_insufficient(
    tmp_path: Path,
    acoustic_status: str,
) -> None:
    """Agent 5 requires usable Agent 4 output."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            acoustic_analysis_status=(
                acoustic_status
            ),
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "did not produce usable acoustic evidence"
        in limitation
        for limitation in result.limitations
    )


def test_unsupported_linguistic_status_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Unsupported Agent 3 status is a state-contract error."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            linguistic_analysis_status=(
                "terminal_failure"
            ),
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_LINGUISTIC_STATUS"
    )


def test_missing_selected_audio_path_returns_terminal_failure(
) -> None:
    """Selected speech path is required."""

    result = validate_accent_classification_input(
        _create_request(
            None
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_PATH_MISSING"
    )


def test_missing_selected_audio_file_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """A nonexistent selected WAV should fail safely."""

    missing_path = (
        tmp_path
        / "missing_selected_speech.wav"
    )

    result = validate_accent_classification_input(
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


def test_directory_path_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """The selected-audio path must reference a file."""

    audio_directory = (
        tmp_path
        / "selected_speech.wav"
    )

    audio_directory.mkdir()

    result = validate_accent_classification_input(
        _create_request(
            audio_directory
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_PATH_INVALID"
    )


def test_empty_wav_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """An empty selected WAV should fail safely."""

    audio_path = (
        tmp_path
        / "selected_speech.wav"
    )

    audio_path.write_bytes(
        b""
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_EMPTY"
    )


def test_corrupted_wav_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """An undecodable WAV should fail safely."""

    audio_path = (
        tmp_path
        / "selected_speech.wav"
    )

    audio_path.write_bytes(
        b"this is not valid wav audio"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_DECODE_FAILED"
    )


def test_wrong_sample_rate_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 5 requires 16 kHz selected audio."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav",
        sample_rate_hz=8_000,
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_SAMPLE_RATE_INVALID"
    )


def test_stereo_audio_returns_terminal_failure(
    tmp_path: Path,
) -> None:
    """Agent 5 requires mono selected audio."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav",
        channels=2,
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SELECTED_AUDIO_CHANNEL_COUNT_INVALID"
    )


def test_short_reported_usable_speech_returns_insufficient(
    tmp_path: Path,
) -> None:
    """Agent 4 usable speech must meet the configured minimum."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            usable_speech_seconds=6.0,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "Usable source speech is below"
        in limitation
        for limitation in result.limitations
    )


def test_short_decoded_wav_returns_insufficient(
    tmp_path: Path,
) -> None:
    """The decoded WAV must also meet the duration minimum."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav",
        duration_seconds=6.0,
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            usable_speech_seconds=12.0,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "decoded selected-speech WAV is shorter"
        in limitation
        for limitation in result.limitations
    )


def test_low_audio_quality_returns_insufficient(
    tmp_path: Path,
) -> None:
    """Low Agent 4 audio quality should stop estimation."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            audio_quality_score=0.40,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "audio-quality score is below"
        in limitation
        for limitation in result.limitations
    )


def test_low_acoustic_reliability_returns_insufficient(
    tmp_path: Path,
) -> None:
    """Low acoustic reliability should stop estimation."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            acoustic_reliability=0.40,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "acoustic-reliability score is below"
        in limitation
        for limitation in result.limitations
    )


@pytest.mark.parametrize(
    "speaker_status",
    [
        "multiple_speakers",
        "uncertain",
    ],
)
def test_unconfirmed_single_speaker_returns_insufficient(
    tmp_path: Path,
    speaker_status: str,
) -> None:
    """Agent 5 currently requires one confirmed speaker."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            speaker_status=speaker_status,
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "requires confirmed single-speaker audio"
        in limitation
        for limitation in result.limitations
    )


def test_missing_acoustic_evidence_returns_insufficient(
    tmp_path: Path,
) -> None:
    """Agent 5 requires at least one acoustic evidence record."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            available_evidence=[
                _create_linguistic_evidence(),
            ],
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "No acoustic evidence records"
        in limitation
        for limitation in result.limitations
    )


def test_missing_selected_segment_ids_returns_insufficient(
    tmp_path: Path,
) -> None:
    """Selected speech must remain traceable to Agent 4 segments."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            selected_segment_ids=[],
        )
    )

    assert (
        result.status
        == "insufficient_evidence"
    )

    assert result.error is None

    assert any(
        "No selected Agent 4 speech-segment IDs"
        in limitation
        for limitation in result.limitations
    )


def test_linguistic_evidence_is_optional(
    tmp_path: Path,
) -> None:
    """Agent 5 may proceed using usable acoustic evidence only."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            linguistic_analysis_status=(
                "no_useful_indicators"
            ),
            linguistic_reliability=None,
            available_evidence=[
                _create_acoustic_evidence(),
            ],
        )
    )

    assert result.status == "success"
    assert result.error is None

    assert (
        result.linguistic_evidence_available
        is False
    )

    assert result.linguistic_evidence_ids == []

    assert any(
        "without linguistic evidence"
        in warning
        for warning in result.warnings
    )


def test_usable_linguistic_status_without_evidence_adds_warning(
    tmp_path: Path,
) -> None:
    """Missing expected linguistic records should add a warning."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            linguistic_analysis_status="success",
            available_evidence=[
                _create_acoustic_evidence(),
            ],
        )
    )

    assert result.status == "success"

    assert any(
        "usable status but no linguistic evidence"
        in warning
        for warning in result.warnings
    )


def test_existing_warnings_and_limitations_are_preserved(
    tmp_path: Path,
) -> None:
    """Existing diagnostics should pass through validation."""

    audio_path = _write_wav(
        tmp_path
        / "selected_speech.wav"
    )

    result = validate_accent_classification_input(
        _create_request(
            audio_path,
            warnings=[
                "Existing warning.",
                "Existing warning.",
            ],
            limitations=[
                "Existing limitation.",
                "Existing limitation.",
            ],
        )
    )

    assert result.status == "success"

    assert result.warnings.count(
        "Existing warning."
    ) == 1

    assert result.limitations == [
        "Existing limitation.",
    ]