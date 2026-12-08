import json
import os
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf
from graph.workflow import (
    accent_classification_node,
    acoustic_analysis_node,
    complete_acoustic_branch_node,
    complete_linguistic_branch_node,
    create_initial_state,
    linguistic_analysis_node,
    parallel_join_node,
    speech_to_text_node,
)


REQUEST_ID = (
    "agent2_to_agent5_live_integration"
)

NORMALIZED_AUDIO_PATH = Path(
    r"D:\OneDrive - Coforge Limited\Desktop"
    r"\multi_agent_accent_detection\storage\temp"
    r"\integration_83ce8825c2744acab4e515e9cda7979e"
    r"\normalized_audio.wav"
)

OUTPUT_DIRECTORY = (
    NORMALIZED_AUDIO_PATH.parent
    / "agent2_to_agent5_integration"
)


def _write_json(
    *,
    output_path: Path,
    payload: Any,
) -> None:
    """Write JSON output in a readable format."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _merge_state_update(
    state: dict[str, Any],
    update: dict[str, Any],
) -> dict[str, Any]:
    """Merge a graph-node update into local integration state."""

    return {
        **state,
        **update,
    }


def _build_agent4_input_payload(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Build the effective Agent 4 input payload."""

    return {
        "request_id": state.get(
            "request_id"
        ),
        "audio_path": state.get(
            "audio_path"
        ),
        "audio_duration_seconds": state.get(
            "audio_duration_seconds"
        ),
        "sample_rate_hz": state.get(
            "audio_sample_rate_hz"
        ),
        "channels": state.get(
            "audio_channels"
        ),
        "expected_single_speaker": True,
        "speaker_status": "single_speaker",
        "minimum_usable_speech_seconds": 10.0,
        "target_usable_speech_seconds": 30.0,
        "maximum_analyzed_speech_seconds": 60.0,
        "feature_schema_version": (
            "acoustic_features_v1"
        ),
    }


def _build_agent5_input_payload(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Build the effective Agent 5 input payload."""

    acoustic_evidence = (
        state.get(
            "acoustic_evidence"
        )
        or []
    )

    linguistic_evidence = (
        state.get(
            "linguistic_evidence"
        )
        or []
    )

    available_evidence: list[
        dict[str, Any]
    ] = []

    for evidence in acoustic_evidence:
        if not isinstance(
            evidence,
            dict,
        ):
            continue

        available_evidence.append(
            {
                **evidence,
                "source": "acoustic",
            }
        )

    for evidence in linguistic_evidence:
        if not isinstance(
            evidence,
            dict,
        ):
            continue

        available_evidence.append(
            {
                **evidence,
                "source": "linguistic",
            }
        )

    linguistic_reliability = (
        state.get(
            "linguistic_overall_quality"
        )
    )

    if not linguistic_evidence:
        linguistic_reliability = None

    return {
        "request_id": state.get(
            "request_id"
        ),
        "parallel_join_complete": state.get(
            "parallel_join_complete"
        ),
        "joined_evidence_ready": state.get(
            "joined_evidence_ready"
        ),
        "acoustic_analysis_status": state.get(
            "acoustic_analysis_status"
        ),
        "linguistic_analysis_status": state.get(
            "linguistic_analysis_status"
        ),
        "selected_audio_path": state.get(
            "acoustic_selected_audio_path"
        ),
        "selected_segment_ids": state.get(
            "acoustic_selected_segment_ids"
        )
        or [],
        "usable_speech_seconds": state.get(
            "acoustic_usable_speech_seconds"
        ),
        "audio_quality_score": state.get(
            "acoustic_audio_quality_score"
        ),
        "acoustic_reliability": state.get(
            "acoustic_reliability_score"
        ),
        "speaker_status": state.get(
            "acoustic_speaker_status"
        ),
        "transcription_quality_score": state.get(
            "transcription_quality_score"
        ),
        "linguistic_reliability": (
            linguistic_reliability
        ),
        "available_evidence": (
            available_evidence
        ),
        "warnings": (
            state.get(
                "join_warnings"
            )
            or []
        ),
        "limitations": (
            state.get(
                "join_limitations"
            )
            or []
        ),
    }


@pytest.mark.integration
def test_live_workflow_from_agent2_to_agent5(
) -> None:
    """
    Run the real workflow from Agent 2 through Agent 5.

    Agent 1 is skipped because normalized_audio.wav already
    exists.

    The test writes:
    - agent2_input_state.json
    - agent2_result.json
    - agent3_result.json
    - agent4_input.json
    - agent4_result.json
    - parallel_join_result.json
    - agent5_input.json
    - agent5_result.json
    - final_state.json
    """

    assert NORMALIZED_AUDIO_PATH.exists(), (
        "Normalized audio file was not found: "
        f"{NORMALIZED_AUDIO_PATH}"
    )

    assert NORMALIZED_AUDIO_PATH.is_file(), (
        "Normalized audio path is not a file: "
        f"{NORMALIZED_AUDIO_PATH}"
    )

    assert (
        NORMALIZED_AUDIO_PATH.stat().st_size
        > 0
    ), "Normalized audio file is empty."

    assert (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    ), (
        "Set GEMINI_API_KEY or GOOGLE_API_KEY before "
        "running the live integration test."
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )
    audio_info = sf.info(
        str(NORMALIZED_AUDIO_PATH)
    )

    actual_audio_duration_seconds = (
        audio_info.frames
        / float(audio_info.samplerate)
    )
    state = create_initial_state(
        video_url=(
            "local://existing-normalized-audio"
        ),
        request_id=REQUEST_ID,
        content_context="unknown",
    )

    # Agent 1 is intentionally skipped. Populate its successful
    # normalized-audio contract manually.
    state.update(
        {
            "current_agent": (
                "video_processing_agent"
            ),
            "workflow_status": "running",
            "video_processing_status": (
                "success"
            ),
            "video_processing_result": {
                "status": "success",
                "request_id": REQUEST_ID,
                "audio_path": str(
                    NORMALIZED_AUDIO_PATH
                ),
            },
            "audio_path": str(
                NORMALIZED_AUDIO_PATH
            ),
            # Update this if the source duration is known.
            # Agent 2 and Agent 4 decode the actual file.
            "audio_duration_seconds": (actual_audio_duration_seconds),
            "audio_sample_rate_hz": (
                audio_info.samplerate
            ),
            "audio_channels": (
                audio_info.channels
            ),
            #"audio_sample_rate_hz": 16_000,
            #"audio_channels": 1,
            "audio_codec": "pcm_s16le",
            "audio_file_size_bytes": (
                NORMALIZED_AUDIO_PATH
                .stat()
                .st_size
            ),
            "source_type": "local_file",
            "source_id": (
                NORMALIZED_AUDIO_PATH.stem
            ),
            "source_url": None,
        }
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent2_input_state.json"
        ),
        payload=state,
    )

    # ---------------------------------------------------------
    # Agent 2
    # ---------------------------------------------------------

    agent2_update = speech_to_text_node(
        state
    )

    state = _merge_state_update(
        state,
        agent2_update,
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent2_result.json"
        ),
        payload=(
            state.get(
                "transcription_result"
            )
        ),
    )

    assert state.get(
        "transcription_status"
    ) in {
        "success",
        "limited",
        "non_english",
        "insufficient_evidence",
    }, (
        "Agent 2 failed: "
        f"{state.get('transcription_result')}"
    )

    # ---------------------------------------------------------
    # Agent 3
    # ---------------------------------------------------------

    transcription_status = state.get(
        "transcription_status"
    )

    if transcription_status in {
        "success",
        "limited",
    }:
        agent3_update = (
            linguistic_analysis_node(
                state
            )
        )

        state = _merge_state_update(
            state,
            agent3_update,
        )

    else:
        # Agent 3 is skipped for controlled Agent 2 outcomes.
        state["linguistic_analysis_status"] = (
            "non_english"
            if transcription_status
            == "non_english"
            else "insufficient_evidence"
        )

        state[
            "linguistic_analysis_result"
        ] = None

        state["linguistic_evidence"] = []

        state["linguistic_overall_quality"] = (
            None
        )

    agent3_completion_update = (
        complete_linguistic_branch_node(
            state
        )
    )

    state = _merge_state_update(
        state,
        agent3_completion_update,
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent3_result.json"
        ),
        payload={
            "status": state.get(
                "linguistic_analysis_status"
            ),
            "result": state.get(
                "linguistic_analysis_result"
            ),
            "evidence": state.get(
                "linguistic_evidence"
            )
            or [],
            "overall_quality": state.get(
                "linguistic_overall_quality"
            ),
            "warnings": state.get(
                "linguistic_warnings"
            )
            or [],
            "limitations": state.get(
                "linguistic_limitations"
            )
            or [],
            "branch_complete": state.get(
                "agent3_branch_complete"
            ),
        },
    )

    # ---------------------------------------------------------
    # Agent 4
    # ---------------------------------------------------------

    agent4_input_payload = (
        _build_agent4_input_payload(
            state
        )
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent4_input.json"
        ),
        payload=agent4_input_payload,
    )

    agent4_update = acoustic_analysis_node(
        state
    )

    state = _merge_state_update(
        state,
        agent4_update,
    )

    agent4_completion_update = (
        complete_acoustic_branch_node(
            state
        )
    )

    state = _merge_state_update(
        state,
        agent4_completion_update,
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent4_result.json"
        ),
        payload=(
            state.get(
                "acoustic_analysis_result"
            )
        ),
    )

    assert state.get(
        "acoustic_analysis_status"
    ) in {
        "success",
        "limited",
        "insufficient_evidence",
        "review_required",
    }, (
        "Agent 4 failed: "
        f"{state.get('acoustic_analysis_result')}"
    )

    # ---------------------------------------------------------
    # Parallel join
    # ---------------------------------------------------------

    join_update = parallel_join_node(
        state
    )

    state = _merge_state_update(
        state,
        join_update,
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "parallel_join_result.json"
        ),
        payload=join_update,
    )

    assert state.get(
        "parallel_join_complete"
    ) is True

    # ---------------------------------------------------------
    # Agent 5 input
    # ---------------------------------------------------------

    agent5_input_payload = (
        _build_agent5_input_payload(
            state
        )
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent5_input.json"
        ),
        payload=agent5_input_payload,
    )

    # Verify that no fabricated linguistic evidence is sent.
    if not (
        state.get(
            "linguistic_evidence"
        )
        or []
    ):
        assert (
            agent5_input_payload[
                "linguistic_reliability"
            ]
            is None
        )

        assert all(
            evidence.get(
                "source"
            )
            != "linguistic"
            for evidence
            in agent5_input_payload[
                "available_evidence"
            ]
        )

    # ---------------------------------------------------------
    # Agent 5
    # ---------------------------------------------------------

    agent5_update = (
        accent_classification_node(
            state
        )
    )

    state = _merge_state_update(
        state,
        agent5_update,
    )

    agent5_result = state.get(
        "accent_classification_result"
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "agent5_result.json"
        ),
        payload=agent5_result,
    )

    _write_json(
        output_path=(
            OUTPUT_DIRECTORY
            / "final_state.json"
        ),
        payload=state,
    )

    assert isinstance(
        agent5_result,
        dict,
    )

    assert agent5_result.get(
        "status"
    ) in {
        "success",
        "ambiguous",
        "insufficient_evidence",
    }, (
        "Agent 5 did not return a controlled result: "
        f"{agent5_result}"
    )

    if (
        agent5_result.get(
            "status"
        )
        == "success"
    ):
        assert agent5_result.get(
            "predicted_accent"
        )

        assert (
            agent5_result.get(
                "top_two_margin",
                -1.0,
            )
            >= 0.0
        )

    print(
        "\nAgent 2 to Agent 5 integration completed."
    )

    print(
        f"Output directory: {OUTPUT_DIRECTORY}"
    )

    print(
        "Agent 5 status: "
        f"{agent5_result.get('status')}"
    )

    print(
        "Predicted accent: "
        f"{agent5_result.get('predicted_accent')}"
    )

    print(
        "Top-two margin: "
        f"{agent5_result.get('top_two_margin')}"
    )