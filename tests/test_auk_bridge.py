"""Tests verifying COOKBOOK.md ChatML prompt formatting and duration estimates."""

from __future__ import annotations

from linepatch.align import ContextWindow, WordToken
from linepatch.auk_bridge import (
    build_auk_instruction,
    build_chatml_messages,
    estimate_target_duration,
)


def test_cookbook_instruction_templates_exact():
    assert build_auk_instruction("replace", old_text="Tuesday", new_text="Thursday") == "Replace 'Tuesday' with 'Thursday'."
    assert build_auk_instruction("replace", old_text="Tuesday,", new_text="Thursday") == "Replace 'Tuesday' with 'Thursday'."
    assert build_auk_instruction("insert_before", new_text="sharp", anchor="noon") == "Add 'sharp' before 'noon'."
    assert build_auk_instruction("insert_after", new_text="sharp", anchor="noon") == "Add 'sharp' after 'noon'."
    assert build_auk_instruction("remove", old_text="actually") == "Remove 'actually'."
    assert (
        build_auk_instruction("lyric_edit", old_text="rear view", new_text="like you")
        == 'Change "rear view" to "like you" in the vocal recording.'
    )
    assert build_auk_instruction("pitch", pitch_semitones=2) == "Raise the pitch by 2 semitones."
    assert build_auk_instruction("pitch", pitch_semitones=-3) == "Lower the pitch by 3 semitones."
    assert build_auk_instruction("speed", speed_factor=1.5) == "Adjust the speech speed to 1.5x."
    assert build_auk_instruction("volume", volume_db=10) == "Increase the volume by 10 dB."
    assert build_auk_instruction("volume", volume_db=-5) == "Decrease the volume by 5 dB."
    assert build_auk_instruction("remove_nonverbal", nonverbal_target="breaths") == "Remove all breaths from the audio."
    assert (
        build_auk_instruction("add_nonverbal", nonverbal_target="cough", anchor="We tested", remove_side="before")
        == "Add a cough before 'We tested'"
    )
    assert (
        build_auk_instruction("add_nonverbal", nonverbal_target="inhale", anchor="noon", remove_side="after")
        == "Add an inhale after 'noon'"
    )
    assert (
        build_auk_instruction("dereverb")
        == "Remove only the room reverberation, preserve everything else, and output audio of the same length."
    )
    assert (
        build_auk_instruction("denoise")
        == "Remove only the background noise, preserve everything else, and output audio of the same length."
    )
    assert (
        build_auk_instruction("enhance")
        == "Preserve all speakers, remove noise and reverberation, and output clean speech of the same length."
    )


def test_chatml_message_structure():
    msgs = build_chatml_messages("Replace 'a' with 'b'.", "slice.wav")
    assert msgs == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Replace 'a' with 'b'."},
                {"type": "audio", "audio": "slice.wav"},
            ],
        }
    ]


def test_duration_estimation_scales_with_task():
    d_pitch = estimate_target_duration("pitch", 8.0, "hello world")
    assert d_pitch == 8.0
    d_speed = estimate_target_duration("speed", 8.0, "hello world", speed_factor=2.0)
    assert abs(d_speed - 4.0) < 1e-6
    d_replace = estimate_target_duration("replace", 6.0, "join us tuesday", old_text="tuesday", new_text="thursday morning")
    assert d_replace > 6.0
